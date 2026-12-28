"""Controlled 224 px vs 448 px RAD-DINO comparison on the cross-corpus TB benchmark (issue #11).

Arms: `r224`, `r448` (primary: the 224 px lung masks transferred to 448 px with nearest neighbour) and `r448_indep`
(secondary: masks generated at 448 px with dilation 12 / closing 6). Both resolutions use the same schedule (32-image
microbatches, accumulation 2, 8 x 150 updates = 76,800 sample draws), the same held-in split, initial head, ordered
training indices and augmentation parameters (drawn in 224 px units). The primary checkpoint is the last one.
Everything is written under `results/resolution_pair/` and `data/resolution_pair/`; historical runs are not reused.
`prepare.json` records hashes of the source caches and of the prepared arrays, and each run records the code it was made
with: after a change to either, `train` redoes the affected runs and `report` refuses the old ones.

    TB_RES=224 python -m datasets.tb_multi.standardize
    TB_RES=448 python -m datasets.tb_multi.standardize
    TB_RES=224 python -m datasets.tb_multi.masks --dilate 6 --min-area 0.05
    python -m datasets.tb_multi.resolution_trial prepare
    python -m datasets.tb_multi.resolution_trial train [--secondary] [--worker 0 --n-workers 1]
    python -m datasets.tb_multi.resolution_trial report
"""
import argparse
import contextlib
import fcntl
import functools
import hashlib
import inspect
import itertools
import json
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from datasets.tb_multi.common import CORPORA, SOURCES, held_in_split, load_all, op_points, save_result
from datasets.tb_multi.loco_train import Net
from datasets.tb_multi.masks import build_masks
from utils.device import get_device

DATA_DIR = "data/resolution_pair"
OUT = "results/resolution_pair"
DROP_LIST = "results/tb_multi_dedup_drop.csv"
IMG_ROOT = {224: "data/tb_multi", 448: "data/tb_multi_448"}
ARMS = {"r224": 224, "r448": 448, "r448_indep": 448}
PRIMARY = ["r224", "r448"]
TARGETS = SOURCES + ["cidrz"]
SEEDS = [0, 1, 2, 3, 4]
SHARED_MASK = dict(dilate=6, close=3, min_area=0.05)
INDEP_MASK = dict(dilate=12, close=6, min_area=0.05)
CFG = dict(model="microsoft/rad-dino", revision="110cbc18d5133582e320b43d53bf5c44e410c936", unfreeze_blocks=6,
           optimizer="AdamW", backbone_lr=1e-4, head_lr=1e-3, weight_decay=0.01, lr_schedule="constant", loss="ce",
           sampler="sbal", augmentation="strong", input="lung", val_fraction=0.1, epochs=8, updates_per_epoch=150,
           microbatch=32, accumulation=2, inference_batch=32)
# fields that must be identical between the two resolutions of a (target, seed) pair
PAIRED = ["train_cases", "val_cases", "eval_cases", "dedup_drop", "init_head", "pretrained_weights", "sample_indices",
          "augmentation"]
N_BOOT = 10000
# mean absolute grey-level difference allowed between a 224 px image and its 448 px version pooled to 224 px; both are
# resized from the same source, and the current corpora differ by at most 1.4
MAX_PAIR_MAD = 3.0


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray)
                 else str(p).encode())
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def _file_sha(path, *stat):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def file_sha(path):
    st = os.stat(path)  # a file is hashed again only when it changed
    return _file_sha(path, st.st_ino, st.st_size, st.st_mtime_ns)


@contextlib.contextmanager
def lock(name, shared=False, wait=False):
    """Advisory lock on DATA_DIR/<name>.lock, released when the process ends."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{name}.lock")
    with open(path, "a") as f:
        try:
            fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"{path} is held by another prepare, train or report process") from None
        yield


def source_paths():
    """The cache files `prepare` reads."""
    paths = [f"{IMG_ROOT[r]}/{c}{e}" for r in (224, 448) for c in CORPORA for e in (".npy", "_meta.csv")]
    return paths + [f"{IMG_ROOT[224]}/{c}_mask{e}" for c in CORPORA for e in (".npy", ".json")]


def load_manifest(arms):
    """prepare.json, after checking that the caches it was built from and the prepared arrays of `arms` are unchanged."""
    path = os.path.join(OUT, "prepare.json")
    if not os.path.exists(path):
        raise ValueError(f"{path} is missing; run `prepare`")
    with open(path) as f:
        prep = json.load(f)
    if "source_sha256" not in prep:
        raise ValueError(f"{path} records no source caches; rerun `prepare`")
    expected = dict(prep["source_sha256"])
    for a in arms:
        expected.update({os.path.join(DATA_DIR, a, f"{c}_lung.npy"): h for c, h in prep["data_sha256"][a].items()})
    changed = [p for p, h in expected.items() if not os.path.exists(p) or file_sha(p) != h]
    if changed:
        raise ValueError(f"changed since `prepare` (rerun it): {', '.join(changed)}")
    return prep


def case_sha(meta, idx):
    m = meta.iloc[idx]
    return sha("\n".join(f"{c}/{i}:{y}" for c, i, y in zip(m.corpus, m.id, m.label)))


def split_cases(meta, target):
    """(train, val, eval) row indices for `target`, and the fingerprint of each list (ids and labels, in order)."""
    is_tr, is_va = held_in_split(meta, [s for s in SOURCES if s != target])
    idx = (np.flatnonzero(is_tr), np.flatnonzero(is_va), np.flatnonzero(meta.domain.values == target))
    return idx, {k: case_sha(meta, i) for k, i in zip(("train_cases", "val_cases", "eval_cases"), idx)}


def stem(arm, target, seed):
    return os.path.join(OUT, "runs", f"{arm}_{target}_s{seed}")


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- prepare

def transfer_mask(masks, size):
    """Nearest-neighbour transfer of binary masks (N, s, s) to an integer multiple `size` of s."""
    k, rest = divmod(size, masks.shape[-1])
    assert rest == 0, f"{size} is not a multiple of {masks.shape[-1]}"
    return masks.repeat(k, axis=1).repeat(k, axis=2)


def check_same_images(lo, hi, name, chunk=500):
    """Raise unless each image of `hi` (N, k*s, k*s), pooled to s px, matches the image of `lo` (N, s, s) in its place."""
    n, s = len(lo), lo.shape[-1]
    k = hi.shape[-1] // s
    mad = np.concatenate([
        np.abs(hi[i:i + chunk].reshape(-1, s, k, s, k).mean((2, 4), dtype=np.float32) - lo[i:i + chunk]).mean((1, 2))
        for i in range(0, n, chunk)])
    bad = np.flatnonzero(mad > MAX_PAIR_MAD)
    assert not len(bad), (f"{name}: {len(bad)} images differ between the two caches (first: row {bad[0]}, mean abs "
                          f"difference {mad[bad[0]]:.1f}); rebuild both with datasets.tb_multi.standardize")


def overlap(a, b):
    """Mean per-image (Dice, IoU) of two boolean mask stacks."""
    inter = (a & b).sum((1, 2)).astype(float)
    total = a.sum((1, 2)) + b.sum((1, 2))
    return float(np.mean(2 * inter / np.maximum(total, 1))), float(np.mean(inter / np.maximum(total - inter, 1)))


def _mask_stats(masks, failed, params):
    return dict(params, coverage=float(masks[~failed].mean()), failures=int(failed.sum()),
                failure_rate=float(failed.mean()))


def prepare():
    with lock("inputs"):  # no run or report may read the arrays while they are rewritten
        _prepare()


def _prepare():
    device = get_device()
    for arm in ARMS:
        os.makedirs(os.path.join(DATA_DIR, arm), exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    stats, hashes = {}, {arm: {} for arm in ARMS}
    manifest = os.path.join(OUT, "prepare.json")
    sources = {path: file_sha(path) for path in source_paths() if os.path.exists(path)}
    for c in CORPORA:
        imgs = {r: np.load(f"{IMG_ROOT[r]}/{c}.npy") for r in (224, 448)}
        metas = [open(f"{IMG_ROOT[r]}/{c}_meta.csv").read().splitlines() for r in (224, 448)]
        for r, x in imgs.items():
            assert x.shape == (len(imgs[224]), r, r), f"{c}: unexpected {r} px cache shape {x.shape}"
        # id/label/corpus are the first three columns; orig_h/w of the hi-res CIDRZ cache differ by construction
        ids = [[line.split(",")[:3] for line in m] for m in metas]
        assert ids[0] == ids[1], f"{c}: the 224 and 448 px caches list different cases"
        check_same_images(imgs[224], imgs[448], c)
        info_path = f"{IMG_ROOT[224]}/{c}_mask.json"
        if not os.path.exists(info_path):
            sys.exit(f"{info_path} is missing; run: TB_RES=224 python -m datasets.tb_multi.masks --dilate 6 --min-area 0.05")
        info = json.load(open(info_path))
        shared = np.load(f"{IMG_ROOT[224]}/{c}_mask.npy")
        assert info["size"] == 224 and all(info[k] == v for k, v in SHARED_MASK.items()), \
            f"{c}: 224 px masks were built with {info}, expected {SHARED_MASK}"
        assert hashlib.sha256(shared.tobytes()).hexdigest() == info["mask_sha256"], f"{c}: {info_path} is stale"
        assert hashlib.sha256(imgs[224].tobytes()).hexdigest() == info.get("image_sha256"), \
            f"{c}: the 224 px masks were not built from the current image cache; rerun datasets.tb_multi.masks"
        assert "failed" in info, f"{c}: {info_path} does not list the failed segmentations; rerun datasets.tb_multi.masks"
        shared_failed = np.zeros(len(shared), bool)
        shared_failed[info["failed"]] = True
        up = transfer_mask(shared, 448)
        indep, indep_failed = build_masks(imgs[448], device, **INDEP_MASK)
        ok = ~(shared_failed | indep_failed)  # a failed segmentation is an all-True placeholder, not a mask
        dice, iou = overlap(up[ok], indep[ok])
        stats[c] = dict(n=len(shared), shared_224=_mask_stats(shared, shared_failed, SHARED_MASK),
                        transferred_448=_mask_stats(up, shared_failed, SHARED_MASK),
                        independent_448=_mask_stats(indep, indep_failed, INDEP_MASK),
                        overlap_cases=int(ok.sum()), dice_transferred_vs_independent=dice,
                        iou_transferred_vs_independent=iou)
        for arm, masks in (("r224", shared), ("r448", up), ("r448_indep", indep)):
            path = os.path.join(DATA_DIR, arm, f"{c}_lung.npy")
            if os.path.exists(manifest):  # an interrupted prepare must not leave a manifest behind
                os.remove(manifest)
            np.save(path, np.where(masks, imgs[ARMS[arm]], 0).astype(np.uint8))
            hashes[arm][c] = file_sha(path)
        print(f"{c}: n={len(shared)} coverage {stats[c]['shared_224']['coverage']:.3f} (independent 448: "
              f"{stats[c]['independent_448']['coverage']:.3f}), failures {int(shared_failed.sum())} "
              f"({int(indep_failed.sum())}), Dice {dice:.3f}", flush=True)
    write_json(manifest, dict(masks=stats, data_sha256=hashes, source_sha256=sources, dedup_drop=file_sha(DROP_LIST)))


# ---------------------------------------------------------------- sampling and augmentation

def sample_indices(labels, domains, sources, seed, target, n_updates, accumulation, microbatch):
    """Source-class balanced draws with replacement: positions into the training set, (updates, accumulation, batch).
    Depends only on (seed, target, training labels), never on the resolution."""
    w = np.zeros(len(labels))
    for s in sources:
        for c in (0, 1):
            cell = (domains == s) & (labels == c)
            if cell.any():
                w[cell] = 1.0 / cell.sum()
    rng = np.random.default_rng([seed, TARGETS.index(target), 1])
    return rng.choice(len(labels), size=(n_updates, accumulation, microbatch), p=w / w.sum())


def draw_augmentation(rng, B):
    """Random parameters of the `strong` augmentation in resolution-independent / 224 px units."""
    u = lambda: rng.random(B) - 0.5
    p = dict(angle=u() * 2 * np.deg2rad(8), scale=1 + u() * 0.2, tx=u() * 0.12, ty=u() * 0.12, gamma=np.exp(u() * 0.8),
             contrast=1 + u() * 0.6, brightness=u() * 0.2, low_res=int(rng.choice([112, 160, 224])),
             use_low_res=rng.random(B) < 0.5)
    box = np.zeros((B, 4), int)  # y0, x0, h, w; h = 0 means no erasing
    fill = np.zeros(B)
    for i in range(B):
        if rng.random() < 0.5:
            h, w = rng.integers(12, 49, 2)
            y0, x0 = (rng.choice([0, 224 - n]) if rng.random() < 0.7 else rng.integers(0, 224 - n + 1) for n in (h, w))
            box[i] = y0, x0, h, w
            fill[i] = rng.random()
    return dict(p, box=box, fill=fill)


def apply_augmentation(x, p):
    """x: (B, 1, S, S) in [0, 1], S a multiple of 224."""
    B, S, dev = x.shape[0], x.shape[-1], x.device
    k = S // 224
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    cos, sin, sc = torch.cos(t(p["angle"])), torch.sin(t(p["angle"])), t(p["scale"])
    theta = torch.stack([torch.stack([cos / sc, -sin / sc, t(p["tx"])], 1),
                         torch.stack([sin / sc, cos / sc, t(p["ty"])], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    v = lambda a: t(a).view(B, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** v(p["gamma"])
    x = ((x - 0.5) * v(p["contrast"]) + 0.5 + v(p["brightness"])).clamp(0, 1)
    if p["low_res"] < 224:
        low = F.interpolate(x, size=(p["low_res"] * k,) * 2, mode="bilinear", align_corners=False)
        low = F.interpolate(low, size=(S, S), mode="bilinear", align_corners=False)
        x = torch.where(torch.as_tensor(p["use_low_res"], device=dev).view(B, 1, 1, 1), low, x)
    for i in range(B):
        y0, x0, h, w = (int(n) * k for n in p["box"][i])
        if h:
            x[i, :, y0:y0 + h, x0:x0 + w] = float(p["fill"][i])
    return x


# ---------------------------------------------------------------- train

def accumulated_step(opt, losses):
    """One optimizer update from `losses`, an iterable of equally sized microbatch loss callables."""
    losses = list(losses)
    opt.zero_grad()
    for loss_fn in losses:
        loss = loss_fn()
        (loss / len(losses)).backward()
    opt.step()
    return loss


@torch.no_grad()
def margins(net, X, idx, device):
    net.eval()
    out = []
    for i in range(0, len(idx), CFG["inference_batch"]):
        xb = torch.from_numpy(X[idx[i:i + CFG["inference_batch"]]]).to(device).float().div(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            f = net.features(xb)
        lg = net.head(f.float())
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


@functools.lru_cache(maxsize=None)
def code_sha():
    """Source of everything that decides what a run is trained on and what it computes."""
    return sha(*(inspect.getsource(f) for f in (load_all, held_in_split, split_cases, sample_indices, draw_augmentation,
                                                apply_augmentation, accumulated_step, margins, Net, op_points,
                                                _train_one)))


def prescribed(r):
    """Whether a result was trained with the current configuration and the full training exposure."""
    n_updates = CFG["epochs"] * CFG["updates_per_epoch"]
    return r["config"] == CFG and r["updates"] == n_updates and \
        r["sample_draws"] == n_updates * CFG["accumulation"] * CFG["microbatch"]


def is_done(arm, target, seed):
    s = stem(arm, target, seed)
    if not all(os.path.exists(s + e) for e in (".json", "_scores.npy", "_extra.npz")):
        return False
    with open(s + ".json") as f:
        r = json.load(f)
    data_sha = load_manifest([arm])["data_sha256"][arm]
    cases = split_cases(load_all(None, root=IMG_ROOT[ARMS[arm]])[1], target)[1]
    return prescribed(r) and r.get("code_sha256") == code_sha() and r["data_sha256"] == data_sha and \
        r["fingerprint"]["dedup_drop"] == file_sha(DROP_LIST) and all(r["fingerprint"][k] == v for k, v in cases.items())


def run(arm, target, seed):
    # one writer per run, and no `prepare` between checking the inputs and reading them
    with lock(f"run-{arm}_{target}_s{seed}"), lock("inputs", shared=True):
        _train_one(arm, target, seed)


def _train_one(arm, target, seed):
    res, device = ARMS[arm], get_device()
    torch.manual_seed(seed)
    data_sha = load_manifest([arm])["data_sha256"][arm]  # also covers the row order of the metadata
    _, meta = load_all(None, root=IMG_ROOT[res])
    arrs = []
    for c in CORPORA:
        path = os.path.join(DATA_DIR, arm, f"{c}_lung.npy")
        arrs.append(np.load(path, mmap_mode="r")[meta[meta.corpus == c].row.values])
    X = np.concatenate(arrs)  # kept in host memory; batches are moved to the device
    y, dom = meta.label.values, meta.domain.values
    srcs = [s for s in SOURCES if s != target]
    (tr_idx, va_idx, te_idx), cases = split_cases(meta, target)

    net = Net("raddino", CFG["unfreeze_blocks"], len(srcs), img_size=res, revision=CFG["revision"])
    torch.manual_seed(seed)  # the head does not depend on what the backbone loader drew
    net.head = nn.Linear(net.dim, 2)
    init_head = sha(net.head.weight.detach().numpy(), net.head.bias.detach().numpy())
    pretrained = sha(*(v.numpy() for v in net.vit.state_dict().values()))
    net.to(device)
    opt = torch.optim.AdamW([{"params": net.backbone_params, "lr": CFG["backbone_lr"]},
                             {"params": list(net.head.parameters()), "lr": CFG["head_lr"]}],
                            weight_decay=CFG["weight_decay"])
    trainable = [p for p in net.parameters() if p.requires_grad]

    n_updates = CFG["epochs"] * CFG["updates_per_epoch"]
    picks = sample_indices(y[tr_idx], dom[tr_idx], srcs, seed, target, n_updates, CFG["accumulation"], CFG["microbatch"])
    aug_rng = np.random.default_rng([seed, TARGETS.index(target), 2])
    aug_hash = hashlib.sha256()

    def microbatch_loss(pick):
        p = draw_augmentation(aug_rng, len(pick))
        for k in sorted(p):
            aug_hash.update(np.asarray(p[k]).tobytes())
        xb = torch.from_numpy(X[pick]).to(device).float().div(255).unsqueeze(1)
        xb = apply_augmentation(xb, p)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            f = net.features(xb)
        return F.cross_entropy(net.head(f.float()), torch.from_numpy(y[pick]).long().to(device))

    def val_auc(s):
        return float(np.mean([roc_auc_score(y[va_idx][dom[va_idx] == d], s[dom[va_idx] == d]) for d in srcs]))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_state, best_update, train_seconds, t0 = -1.0, None, 0, 0.0, time.time()
    updates = draws = 0
    for ep in range(CFG["epochs"]):
        net.train()
        start = time.time()
        for step in picks[ep * CFG["updates_per_epoch"]:(ep + 1) * CFG["updates_per_epoch"]]:
            loss = accumulated_step(opt, [lambda m=m: microbatch_loss(tr_idx[m]) for m in step])
            updates += 1
            draws += step.size
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.time() - start
        sv = margins(net, X, va_idx, device)
        val = val_auc(sv)
        print(f"[{arm} {target} s{seed}] epoch {ep} loss {loss.item():.3f} val_mean_auc {val:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val > best:
            best, best_update = val, updates
            best_state = [p.detach().cpu().clone() for p in trainable]
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0

    def evaluate():
        sv = margins(net, X, va_idx, device)
        start = time.time()
        st = margins(net, X, te_idx, device)  # ends with a device -> host copy, so the clock covers the work
        throughput = len(te_idx) / (time.time() - start)
        thr = float(np.quantile(sv[y[va_idx] == 1], 0.10))  # pooled held-in val: 90% sensitivity
        yt = y[te_idx]
        return st, sv, throughput, dict(auc=float(roc_auc_score(yt, st)), thr=thr, val_mean_auc=val_auc(sv),
                                        **op_points(yt, st, thr))

    s_final, v_final, throughput, final = evaluate()
    with torch.no_grad():
        for p, b in zip(trainable, best_state):
            p.copy_(b)
    s_best, v_best, _, best_metrics = evaluate()

    result = dict(
        arm=arm, res=res, target=target, seed=seed, config=CFG, data_sha256=data_sha, code_sha256=code_sha(),
        fingerprint=dict(cases, dedup_drop=file_sha(DROP_LIST), init_head=init_head,
                         pretrained_weights=pretrained, sample_indices=sha(picks),
                         augmentation=aug_hash.hexdigest()),
        updates=updates, sample_draws=draws, n=len(te_idx), pos=int(y[te_idx].sum()), final=final,
        best_val=dict(best_metrics, update=best_update),
        cost=dict(train_seconds=train_seconds, wall_seconds=time.time() - t0, peak_train_gpu_gb=peak_gb,
                  inference_images_per_s=throughput),
        environment=dict(torch=torch.__version__, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu"))
    publish(stem(arm, target, seed), result, s_final, val_final=v_final, val_best=v_best, test_best=s_best)
    print(f"RESULT {arm} {target} s{seed} final AUC {final['auc']:.3f} best-val AUC {best_metrics['auc']:.3f}", flush=True)


def publish(out, result, scores, **extra):
    """Write the three files of a run as one set: readers hold the same lock, and the JSON is written last."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with lock("publish", wait=True):
        if os.path.exists(out + ".json"):
            os.remove(out + ".json")
        np.savez(out + "_extra.tmp.npz", **extra)
        os.replace(out + "_extra.tmp.npz", out + "_extra.npz")
        save_result(out, result, scores)


def worker_jobs(arms, worker, n_workers):
    """(arm, target, seed) jobs of one worker. Sharding is by (target, seed) pair, so that the arms being compared run on
    the same device."""
    pairs = [(t, s) for s in SEEDS for t in TARGETS]
    return [(arm, t, s) for t, s in pairs[worker::n_workers] for arm in arms]


def mismatched(arms, target, seed):
    """Whether all runs of a pair exist but differ in cases, weights, draws or augmentation."""
    paths = [stem(a, target, seed) + ".json" for a in arms]
    if not all(os.path.exists(p) for p in paths):
        return False
    prints = []
    for p in paths:
        with open(p) as f:
            prints.append(json.load(f)["fingerprint"])
    return any(x[k] != prints[0][k] for x in prints[1:] for k in PAIRED)


def train(arms, worker, n_workers):
    # one fresh process per run: clean GPU state, per-run peak memory, and a crash does not stop the remaining runs
    ctx = multiprocessing.get_context("spawn")
    load_manifest(arms)  # fail once here rather than in every run

    def launch(arm, t, s):
        job = ctx.Process(target=run, args=(arm, t, s))
        job.start()
        job.join()
        return job.exitcode == 0

    failed = 0
    for (t, s), jobs in itertools.groupby(worker_jobs(arms, worker, n_workers), key=lambda j: j[1:]):
        pair = [arm for arm, _, _ in jobs]
        done = [a for a in pair if is_done(a, t, s)]
        errors = sum(not launch(a, t, s) for a in pair if a not in done)
        if not errors and done and mismatched(pair, t, s):  # an earlier run disagrees with a new one: redo it too
            errors += sum(not launch(a, t, s) for a in done)
        if not errors and mismatched(pair, t, s):
            print(f"{t} s{s}: the runs of this pair still differ in their paired fingerprints", flush=True)
            errors += 1
        failed += errors
    print(f"DONE worker {worker} ({failed} failed)", flush=True)
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------- report

def check_pairs(runs, arms):
    """runs[(arm, target, seed)] -> result JSON. Raise ValueError listing every run or pair that must not be compared."""
    bad = []
    for t in TARGETS:
        for s in SEEDS:
            missing = [a for a in arms if (a, t, s) not in runs]
            if missing:
                bad.append(f"{t} s{s}: missing {', '.join(missing)}")
                continue
            for a in arms:
                r = runs[a, t, s]
                if not prescribed(r):
                    bad.append(f"{a} {t} s{s}: not the prescribed configuration / training exposure")
            ref = runs[arms[0], t, s]["fingerprint"]
            for a in arms[1:]:
                diff = [k for k in PAIRED if runs[a, t, s]["fingerprint"][k] != ref[k]]
                if diff:
                    bad.append(f"{t} s{s}: {arms[0]} and {a} differ in {', '.join(diff)}")
    if bad:
        raise ValueError("cannot compare:\n  " + "\n  ".join(bad))


def weighted_aucs(y, s, W):
    """AUROC of scores `s` under each row of case weights `W` (B, n); ties count one half."""
    order = np.argsort(s, kind="mergesort")
    s, y, W = s[order], y[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(W * (y == 1), starts, axis=1)
    neg = np.add.reduceat(W * (y == 0), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def resample_weights(y, groups, rng, B):
    """(B, n) case multiplicities: patients (`groups`) drawn with replacement within label strata (a patient with any
    positive examination counts as positive)."""
    _, g = np.unique(groups, return_inverse=True)
    positive = np.zeros(g.max() + 1, bool)
    positive[g[y == 1]] = True
    counts = np.zeros((B, len(positive)))
    for stratum in (positive, ~positive):
        ids = np.flatnonzero(stratum)
        counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B)
    return counts[:, g]


def paired_bootstrap(data, macro_targets, n_boot=N_BOOT, seed=0, chunk=500):
    """data[target] = (y, groups, scores_a, scores_b) with scores (seeds, n). Returns bootstrap replicates of the mean
    over seeds of AUROC_b - AUROC_a per target, and of their equal-weight mean over `macro_targets`. Training seeds are
    resampled jointly across targets; cases are shared by both arms and all seeds."""
    rng = np.random.default_rng(seed)
    n_seeds = len(next(iter(data.values()))[2])
    reps = {t: [] for t in data}
    for start in range(0, n_boot, chunk):
        B = min(chunk, n_boot - start)
        seed_w = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=B) / n_seeds
        for t, (y, groups, a, b) in data.items():
            W = resample_weights(y, groups, rng, B)
            diff = np.stack([weighted_aucs(y, b[i], W) - weighted_aucs(y, a[i], W) for i in range(n_seeds)], 1)
            reps[t].append((diff * seed_w).sum(1))
    reps = {t: np.concatenate(v) for t, v in reps.items()}
    reps["macro"] = np.mean([reps[t] for t in macro_targets], axis=0)
    return reps


def conclusion(lo, hi):
    if lo > 0:
        return "448 px gives a statistically supported improvement (primary paired 95% CI entirely above zero)."
    if hi < 0:
        return "448 px is worse than 224 px (primary paired 95% CI entirely below zero)."
    return "Inconclusive: the primary paired 95% CI includes zero. This does not establish equivalence."


def _load_runs():
    runs, scores, extra = {}, {}, {}
    for arm in ARMS:
        for t in TARGETS:
            for s in SEEDS:
                path = stem(arm, t, s)
                if os.path.exists(path + ".json"):
                    runs[arm, t, s] = json.load(open(path + ".json"))
                    scores[arm, t, s] = np.load(path + "_scores.npy")
                    extra[arm, t, s] = np.load(path + "_extra.npz")["test_best"]
    return runs, scores, extra


def _zs(s):
    return (s - s.mean()) / (s.std() + 1e-8)


def _pm(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def verify_runs(arms, runs, scores, meta, prep):
    """Raise ValueError unless the runs of `arms` are paired and were trained and scored on the current inputs."""
    check_pairs(runs, arms)
    for t in TARGETS:
        current = split_cases(meta, t)[1]
        n = int((meta.domain.values == t).sum())
        for a in arms:
            for s in SEEDS:
                r = runs[a, t, s]
                if any(r["fingerprint"][k] != v for k, v in current.items()) or len(scores[a, t, s]) != n:
                    raise ValueError(f"{a} {t} s{s}: train/val/eval cases differ from the current caches")
                if r["data_sha256"] != prep["data_sha256"][a]:
                    raise ValueError(f"{a} {t} s{s}: trained on inputs other than the current `prepare` output")
                if r.get("code_sha256") != code_sha():
                    raise ValueError(f"{a} {t} s{s}: made with other training code than the current one")
                if not np.isfinite(scores[a, t, s]).all():
                    raise ValueError(f"{a} {t} s{s}: non-finite scores")


def report():
    with lock("inputs", shared=True):
        _report()


def _report():
    with lock("publish", shared=True, wait=True):
        runs, scores, best_scores = _load_runs()
    prep = load_manifest(PRIMARY)
    _, meta = load_all(None, root=IMG_ROOT[224])
    verify_runs(PRIMARY, runs, scores, meta, prep)
    secondary, skipped = any(a == "r448_indep" for a, _, _ in runs), ""
    if secondary:
        try:
            load_manifest(["r448_indep"])
            verify_runs(PRIMARY + ["r448_indep"], runs, scores, meta, prep)
        except ValueError as e:
            secondary, skipped = False, str(e)
            print(f"secondary comparison left out: {e}", file=sys.stderr)
    cases = {}
    for t in TARGETS:
        m = meta[meta.domain == t]
        # CIDRZ has one examination per participant; the other releases publish no patient identifier
        groups = m.id.astype(str).values
        if "patient_id" in m:
            groups = m.patient_id.where(m.patient_id.notna(), m.id).astype(str).values
        cases[t] = (m.label.values, groups)

    summary, L = {}, ["# 224 px vs 448 px RAD-DINO, controlled comparison", ""]
    comparisons = [("r448", "Primary: 224 px masks transferred to 448 px")]
    if secondary:
        comparisons.append(("r448_indep", "Secondary: independently generated 448 px masks"))
    for arm, title in comparisons:
        for scoreset, label in ((scores, f"final checkpoint (update {CFG['epochs'] * CFG['updates_per_epoch']})"),
                                (best_scores, "best source-validation checkpoint (sensitivity analysis)")):
            aucs = {a: {t: np.array([roc_auc_score(cases[t][0], scoreset[a, t, s]) for s in SEEDS]) for t in TARGETS}
                    for a in ("r224", arm)}
            data = {t: (*cases[t], *(np.stack([scoreset[a, t, s] for s in SEEDS]) for a in ("r224", arm)))
                    for t in TARGETS}
            reps = paired_bootstrap(data, SOURCES)
            L += [f"## {title} - {label}", "", "| Target | 224 AUROC ± SD | 448 AUROC ± SD | Paired Δ | 95% CI |",
                  "|---|---|---|---|---|"]
            rows = {}
            for t in SOURCES + ["macro", "cidrz"]:
                if t == "macro":
                    a, b = (np.mean([aucs[x][u] for u in SOURCES], axis=0) for x in ("r224", arm))
                    name = "**Macro-average (LOCO)**"
                else:
                    a, b, name = aucs["r224"][t], aucs[arm][t], {"cidrz": "CIDRZ (external)"}.get(t, t)
                lo, hi = np.percentile(reps[t], [2.5, 97.5])
                rows[t] = dict(auc_224=a.tolist(), auc_448=b.tolist(), delta=float(np.mean(b - a)), ci=[lo, hi])
                L.append(f"| {name} | {_pm(a)} | {_pm(b)} | {np.mean(b - a):+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            L.append("")
            if scoreset is scores and arm == "r448":  # only the primary comparison supports a conclusion
                L += [conclusion(*rows["macro"]["ci"]), ""]
            summary[f"{arm}/{'final' if scoreset is scores else 'best_val'}"] = rows

    if skipped:
        L += ["## Secondary: independently generated 448 px masks", "",
              "Left out: the secondary runs are incomplete or do not match.", "", "```", skipped, "```", ""]
    arms = ["r224"] + [a for a, _ in comparisons]
    L += ["SD is over training seeds. CIs: {:,} paired bootstrap replicates (seeds resampled jointly, cases "
          "stratified by label; CIDRZ is one examination per participant, the other releases give no patient IDs, so "
          "cases are resampled). Single-corpus rows are exploratory (no multiplicity correction).".format(N_BOOT), "",
          "## Secondary metrics (final checkpoint, mean over seeds)", "",
          "| Target | Arm | Seed-ensemble AUROC | Sens@70% spec | Spec@90% sens | Transfer sens | Transfer spec |",
          "|---|---|---|---|---|---|---|"]
    for t in TARGETS:
        for a in arms:
            ens = roc_auc_score(cases[t][0], np.mean([_zs(scores[a, t, s]) for s in SEEDS], axis=0))
            m = [np.mean([runs[a, t, s]["final"][k] for s in SEEDS])
                 for k in ("sens_at_spec70", "spec_at_sens90", "transfer_sens", "transfer_spec")]
            L.append(f"| {t} | {a} | {ens:.3f} | " + " | ".join(f"{v:.3f}" for v in m) + " |")
    L += ["", "## Computational cost (mean over runs)", "",
          "| Arm | Training time (min) | Peak training GPU memory (GiB) | Inference (images/s) | Devices |",
          "|---|---|---|---|---|"]
    for a in arms:
        rs = [runs[a, t, s] for t in TARGETS for s in SEEDS]
        c = {k: np.mean([r["cost"][k] for r in rs]) for k in rs[0]["cost"]}
        L.append(f"| {a} | {c['train_seconds'] / 60:.1f} | {c['peak_train_gpu_gb']:.1f} | "
                 f"{c['inference_images_per_s']:.0f} | {', '.join(sorted({r['environment']['device'] for r in rs}))} |")
    L += ["", "## Lung masks", "",
          "Shared: dilation 6, closing 3, min area 5% at 224 px. Independent: dilation 12, closing 6, min area 5% at 448 px.",
          "", "| Corpus | n | Coverage shared | Coverage independent | Failures shared | Failures independent | Dice |",
          "|---|---|---|---|---|---|---|"]
    for c, m in prep["masks"].items():
        a, b = m["shared_224"], m["independent_448"]
        L.append(f"| {c} | {m['n']} | {a['coverage']:.3f} | {b['coverage']:.3f} | {a['failures']} ({a['failure_rate']:.1%}) | "
                 f"{b['failures']} ({b['failure_rate']:.1%}) | {m['dice_transferred_vs_independent']:.3f} |")
    write_json(os.path.join(OUT, "report.json"), summary)
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    tr = sub.add_parser("train")
    tr.add_argument("--secondary", action="store_true", help="also train the independently masked 448 px arm")
    tr.add_argument("--worker", type=int, default=0)
    tr.add_argument("--n-workers", type=int, default=1)
    one = sub.add_parser("run", help="a single training run")
    one.add_argument("--arm", required=True, choices=list(ARMS))
    one.add_argument("--target", required=True, choices=TARGETS)
    one.add_argument("--seed", type=int, required=True)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train":
        if not 0 <= args.worker < args.n_workers:
            ap.error(f"--worker must be in [0, --n-workers), got {args.worker} of {args.n_workers}")
        train(PRIMARY + (["r448_indep"] if args.secondary else []), args.worker, args.n_workers)
    elif args.cmd == "run":
        run(args.arm, args.target, args.seed)
    else:
        report()


if __name__ == "__main__":
    main()
