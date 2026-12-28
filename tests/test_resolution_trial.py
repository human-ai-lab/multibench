"""Pairing guarantees and statistics of the controlled 224 vs 448 px comparison."""
import json
import os

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

# pandas is an optional extra (`.[tb_multi]`), not in requirements.txt; the test workflow installs it separately.
pd = pytest.importorskip("pandas")

from datasets.tb_cxr_qatar.lung_mask_preprocess import refine_mask  # noqa: E402
from datasets.tb_multi import resolution_trial as rt  # noqa: E402


def test_mask_transfer_is_nearest_neighbour():
    m = np.random.default_rng(0).random((2, 4, 4)) > 0.5
    up = rt.transfer_mask(m, 8)
    assert up.shape == (2, 8, 8)
    for dy in (0, 1):
        for dx in (0, 1):
            np.testing.assert_array_equal(up[:, dy::2, dx::2], m)


def test_augmentation_has_the_same_geometry_at_both_resolutions():
    ramp = torch.linspace(0.2, 0.8, 224).repeat(224, 1)
    x224 = (ramp * ramp.T).expand(8, 1, 224, 224).clone()
    x448 = torch.nn.functional.interpolate(x224, size=(448, 448), mode="bilinear", align_corners=False)
    params = rt.draw_augmentation(np.random.default_rng(3), 8)
    assert (params["box"][:, 2] > 0).any()  # erasing is exercised
    a = rt.apply_augmentation(x224, params)
    b = torch.nn.functional.avg_pool2d(rt.apply_augmentation(x448, params), 2)
    assert (a - b).abs().mean() < 0.005


@pytest.mark.parametrize("size", [224, 448])
def test_augmentation_applies_known_parameters(size):
    k = size // 224
    x = torch.zeros(1, 1, size, size)
    x[..., 80 * k:144 * k, 80 * k:144 * k] = 0.5
    params = dict(angle=np.zeros(1), scale=np.ones(1), tx=np.array([0.25]), ty=np.zeros(1), gamma=np.array([2.0]),
                  contrast=np.array([2.0]), brightness=np.array([0.1]), low_res=224, use_low_res=np.zeros(1, bool),
                  box=np.array([[0, 0, 10, 20]]), fill=np.array([0.7]))
    # tx = 0.25 moves the content left by an eighth of the image (28 px at 224); 0.5 -> gamma 0.25 -> contrast 0 -> 0.1
    expected = torch.zeros_like(x)
    expected[..., 80 * k:144 * k, 52 * k:116 * k] = 0.1
    expected[..., :10 * k, :20 * k] = 0.7
    torch.testing.assert_close(rt.apply_augmentation(x, params), expected, atol=1e-3, rtol=0)


def test_sampling_is_seeded_and_source_class_balanced():
    counts = {("qatar", 0): 700, ("qatar", 1): 100, ("nlm", 0): 50, ("nlm", 1): 150}
    domains = np.concatenate([[d] * n for (d, _), n in counts.items()])
    labels = np.concatenate([[c] * n for (_, c), n in counts.items()])
    args = (labels, domains, ["qatar", "nlm"], 1, "tbx11k", 50, 2, 32)
    picks = rt.sample_indices(*args)
    assert picks.shape == (50, 2, 32)
    np.testing.assert_array_equal(picks, rt.sample_indices(*args))
    for d, c in counts:
        assert abs(((domains[picks] == d) & (labels[picks] == c)).mean() - 0.25) < 0.03


def test_accumulation_matches_one_large_batch():
    x, y = torch.randn(8, 3), torch.arange(8) % 2

    def fresh():
        torch.manual_seed(0)
        return torch.nn.Linear(3, 2)

    def grads(chunks):
        net = fresh()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        rt.accumulated_step(opt, [lambda i=i: torch.nn.functional.cross_entropy(net(x[i]), y[i]) for i in chunks])
        return net.weight.detach()

    idx = torch.arange(8)
    large = grads([idx])
    assert not torch.allclose(large, fresh().weight)  # a step was taken
    torch.testing.assert_close(grads(idx.chunk(2)), large)


def test_weighted_aucs_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 60), rng.integers(0, 8, 60).astype(float)
    W = rng.integers(0, 4, (5, 60)).astype(float)
    expected = [roc_auc_score(y, s, sample_weight=w) for w in W]
    np.testing.assert_allclose(rt.weighted_aucs(y, s, W), expected)


def test_resampling_keeps_patients_and_strata_together():
    y = np.array([1, 1, 0, 0, 0, 1])
    groups = np.array(["a", "a", "b", "c", "c", "d"])
    W = rt.resample_weights(y, groups, np.random.default_rng(0), 200)
    np.testing.assert_array_equal(W[:, 0], W[:, 1])
    np.testing.assert_array_equal(W[:, 3], W[:, 4])
    assert (W[:, [0, 5]].sum(1) == 2).all() and (W[:, [2, 3]].sum(1) == 2).all()


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    y = np.arange(200) % 2
    weak = y + rng.normal(0, 2, (5, 200))
    strong = y + rng.normal(0, 0.3, (5, 200))
    groups = np.arange(200)
    same = rt.paired_bootstrap({"a": (y, groups, weak, weak)}, ["a"], n_boot=200)
    assert np.all(same["macro"] == 0)
    better = rt.paired_bootstrap({"a": (y, groups, weak, strong)}, ["a"], n_boot=200)
    assert np.percentile(better["macro"], 2.5) > 0


def _runs():
    n = rt.CFG["epochs"] * rt.CFG["updates_per_epoch"]
    return {(a, t, s): dict(config=dict(rt.CFG), updates=n, sample_draws=76800,
                            fingerprint={k: f"{k}-{t}-{s}" for k in rt.PAIRED})
            for a in rt.PRIMARY for t in rt.TARGETS for s in rt.SEEDS}


def test_check_pairs_accepts_matched_runs():
    rt.check_pairs(_runs(), rt.PRIMARY)


@pytest.mark.parametrize("break_it, message", [
    (lambda r: r.pop(("r448", "nlm", 2)), "missing r448"),
    (lambda r: r["r448", "nlm", 2]["fingerprint"].update(sample_indices="x"), "differ in sample_indices"),
    (lambda r: r["r448", "nlm", 2].update(sample_draws=38400), "training exposure"),
])
def test_check_pairs_rejects_mismatches(break_it, message):
    runs = _runs()
    break_it(runs)
    with pytest.raises(ValueError, match=message):
        rt.check_pairs(runs, rt.PRIMARY)


@pytest.mark.parametrize("n_workers", [1, 2, 3])
def test_workers_keep_pairs_together_and_cover_all_jobs(n_workers):
    arms = rt.PRIMARY + ["r448_indep"]
    shards = [rt.worker_jobs(arms, w, n_workers) for w in range(n_workers)]
    for jobs in shards:
        assert {(t, s, a) for a, t, s in jobs} == {(t, s, a) for _, t, s in jobs for a in arms}
    pairs = [(t, s) for s in rt.SEEDS for t in rt.TARGETS]
    for w, jobs in enumerate(shards):
        assert jobs == [(a, t, s) for t, s in pairs[w::n_workers] for a in arms]
    assert sorted(j for jobs in shards for j in jobs) == sorted((a, t, s) for a in arms for t, s in pairs)


def test_zero_closing_iterations_keeps_the_mask():
    m = np.zeros((20, 20), bool)
    m[4:16, 4:16] = True
    np.testing.assert_array_equal(refine_mask(m, 0, 0), m)


def _run_that_fails_for_r448(arm, target, seed):
    if arm == "r448":
        raise RuntimeError("boom")


def test_train_counts_failed_runs_and_carries_on(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(rt, "OUT", str(tmp_path))
    monkeypatch.setattr(rt, "load_manifest", lambda arms: None)
    monkeypatch.setattr(rt, "run", _run_that_fails_for_r448)
    monkeypatch.setattr(rt, "is_done", lambda *job: False)
    monkeypatch.setattr(rt, "worker_jobs", lambda *a: [("r448", "nlm", 0), ("r224", "nlm", 0), ("r448", "nlm", 1)])
    with pytest.raises(SystemExit) as exit_info:
        rt.train(rt.PRIMARY, 0, 1)
    assert exit_info.value.code == 1
    assert "(2 failed)" in capsys.readouterr().out


def _run_that_records_new_weights(arm, target, seed):
    out = os.environ["TRIAL_TEST_OUT"]
    with open(os.path.join(out, "launched"), "a") as f:
        f.write(arm + "\n")
    with open(os.path.join(out, "runs", f"{arm}_{target}_s{seed}.json"), "w") as f:
        json.dump(dict(fingerprint={k: "new" for k in rt.PAIRED}), f)


def test_train_redoes_the_finished_run_of_a_mismatched_pair(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "OUT", str(tmp_path))
    monkeypatch.setenv("TRIAL_TEST_OUT", str(tmp_path))
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "r224_nlm_s0.json").write_text(json.dumps(dict(fingerprint={k: "old" for k in rt.PAIRED})))
    monkeypatch.setattr(rt, "run", _run_that_records_new_weights)
    monkeypatch.setattr(rt, "load_manifest", lambda arms: None)
    monkeypatch.setattr(rt, "is_done", lambda arm, t, s: arm == "r224")
    monkeypatch.setattr(rt, "worker_jobs", lambda *a: [("r224", "nlm", 0), ("r448", "nlm", 0)])
    with pytest.raises(SystemExit) as exit_info:
        rt.train(rt.PRIMARY, 0, 1)
    assert exit_info.value.code == 0
    assert (tmp_path / "launched").read_text().split() == ["r448", "r224"]


@pytest.mark.parametrize("change", [dict(code_sha256="old"), dict(updates=600), dict(sample_draws=38400)])
def test_stale_runs_are_not_done(monkeypatch, tmp_path, change):
    monkeypatch.setattr(rt, "OUT", str(tmp_path))
    monkeypatch.setattr(rt, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(rt, "load_manifest", lambda arms: dict(data_sha256={"r224": "d"}))
    monkeypatch.setattr(rt, "load_all", lambda *a, **k: (None, None))
    monkeypatch.setattr(rt, "split_cases", lambda meta, target: (None, {}))
    monkeypatch.setattr(rt, "code_sha", lambda: "c")
    result = dict(_runs()["r224", "nlm", 0], code_sha256="c", data_sha256="d",
                  fingerprint=dict(dedup_drop=rt.file_sha(rt.DROP_LIST)))
    out = rt.stem("r224", "nlm", 0)
    for r, done in ((result, True), (dict(result, **change), False)):
        rt.publish(out, r, np.zeros(2))
        assert rt.is_done("r224", "nlm", 0) is done


def test_locks_exclude_a_second_writer(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "DATA_DIR", str(tmp_path))
    with rt.lock("inputs", shared=True), rt.lock("inputs", shared=True):
        with pytest.raises(RuntimeError, match="held"):
            rt.prepare()
    with rt.lock("run-r224_nlm_s0"), pytest.raises(RuntimeError, match="held"):
        rt.run("r224", "nlm", 0)


@pytest.fixture
def caches(monkeypatch, tmp_path):
    """One tiny corpus in both cache resolutions: image 0 has a full-frame mask, image 1 failed, image 2 is ordinary."""
    lo = np.random.default_rng(0).integers(1, 256, (3, 224, 224)).astype(np.uint8)
    roots = {r: str(tmp_path / str(r)) for r in (224, 448)}
    for r, img in ((224, lo), (448, rt.transfer_mask(lo, 448))):
        os.makedirs(roots[r])
        np.save(f"{roots[r]}/toy.npy", img)
        with open(f"{roots[r]}/toy_meta.csv", "w") as f:
            f.write("id,label,corpus\na,0,toy\nb,1,toy\nc,0,toy\n")
    masks = np.ones((3, 224, 224), bool)
    masks[2, :, 112:] = False
    np.save(f"{roots[224]}/toy_mask.npy", masks)
    rt.write_json(f"{roots[224]}/toy_mask.json", dict(
        rt.SHARED_MASK, size=224, failed=[1], mask_sha256=rt.sha(masks.tobytes()), image_sha256=rt.sha(lo.tobytes())))
    for name, value in (("IMG_ROOT", roots), ("CORPORA", ["toy"]), ("DATA_DIR", str(tmp_path / "data")),
                        ("OUT", str(tmp_path / "out"))):
        monkeypatch.setattr(rt, name, value)
    # stands in for the segmentation model: the transferred masks, failing on image 2
    indep = rt.transfer_mask(masks, 448)
    indep[2] = True
    monkeypatch.setattr(rt, "build_masks", lambda img, device, **k: (indep, np.array([False, False, True])))
    return roots


def test_prepare_uses_the_recorded_failures(caches):
    rt.prepare()
    stats = rt.load_manifest(list(rt.ARMS))["masks"]["toy"]
    assert stats["shared_224"]["failures"] == 1  # the full-frame mask of image 0 is not a failure
    assert stats["shared_224"]["coverage"] == 0.75
    assert stats["overlap_cases"] == 1 and stats["dice_transferred_vs_independent"] == 1.0


@pytest.mark.parametrize("path", ["224/toy_meta.csv", "448/toy.npy", "224/toy_mask.npy", "data/r448/toy_lung.npy"])
def test_manifest_rejects_changed_files(caches, tmp_path, path):
    rt.prepare()
    with open(tmp_path / path, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="changed since"):
        rt.load_manifest(rt.PRIMARY)


def test_prepare_rejects_caches_of_different_images(caches):
    hi = np.load(f"{caches[448]}/toy.npy")
    np.save(f"{caches[448]}/toy.npy", hi[[1, 0, 2]])
    with pytest.raises(AssertionError, match="differ between the two caches"):
        rt.prepare()
