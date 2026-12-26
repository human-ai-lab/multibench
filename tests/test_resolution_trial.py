"""Pairing guarantees and statistics of the controlled 224 vs 448 px comparison."""
import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

# pandas is an optional extra (`.[tb_multi]`), not in requirements.txt, which CI installs.
pytest.importorskip("pandas")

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


def test_sampling_is_seeded_and_source_class_balanced():
    labels = np.r_[np.zeros(900), np.ones(100)].astype(int)
    domains = np.array(["qatar"] * 900 + ["nlm"] * 100)
    args = (labels, domains, ["qatar", "nlm"], 1, "tbx11k", 50, 2, 32)
    picks = rt.sample_indices(*args)
    assert picks.shape == (50, 2, 32)
    np.testing.assert_array_equal(picks, rt.sample_indices(*args))
    assert abs(labels[picks].mean() - 0.5) < 0.05


def test_accumulation_matches_one_large_batch():
    x, y = torch.randn(8, 3), torch.arange(8) % 2

    def grads(chunks):
        torch.manual_seed(0)
        net = torch.nn.Linear(3, 2)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        rt.accumulated_step(opt, [lambda i=i: torch.nn.functional.cross_entropy(net(x[i]), y[i]) for i in chunks])
        return net.weight.detach()

    idx = torch.arange(8)
    torch.testing.assert_close(grads(idx.chunk(2)), grads([idx]))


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
    assert sum(map(len, shards)) == len({j for jobs in shards for j in jobs}) == len(arms) * 25


def test_zero_closing_iterations_keeps_the_mask():
    m = np.zeros((20, 20), bool)
    m[4:16, 4:16] = True
    np.testing.assert_array_equal(refine_mask(m, 0, 0), m)


def _run_that_fails_for_r448(arm, target, seed):
    if arm == "r448":
        raise RuntimeError("boom")


def test_train_counts_failed_runs_and_carries_on(monkeypatch, capsys):
    monkeypatch.setattr(rt, "run", _run_that_fails_for_r448)
    monkeypatch.setattr(rt, "is_done", lambda *job: False)
    monkeypatch.setattr(rt, "worker_jobs", lambda *a: [("r448", "nlm", 0), ("r224", "nlm", 0), ("r448", "nlm", 1)])
    with pytest.raises(SystemExit) as exit_info:
        rt.train(rt.PRIMARY, 0, 1)
    assert exit_info.value.code == 1
    assert "(2 failed)" in capsys.readouterr().out
