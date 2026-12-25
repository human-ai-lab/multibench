"""save_result must never leave a JSON next to truncated scores or scores from another run."""
import json

import numpy as np
import pytest

# pandas is an optional extra (`.[tb_multi]`), not in requirements.txt, which CI installs.
pytest.importorskip("pandas")

from datasets.tb_multi import common  # noqa: E402


def test_save_result_replaces_pair(tmp_path):
    stem = str(tmp_path / "m_qatar_s0")
    common.save_result(stem, {"auc": 0.5}, np.zeros(3))
    common.save_result(stem, {"auc": np.float32(0.75)}, np.ones(4))
    scores = np.load(stem + "_scores.npy")
    assert scores.dtype == np.float32 and scores.tolist() == [1, 1, 1, 1]
    assert json.load(open(stem + ".json"))["auc"] == 0.75
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m_qatar_s0.json", "m_qatar_s0_scores.npy"]


@pytest.mark.parametrize("module, func", [("np", "save"), ("json", "dump")])
def test_interrupted_save_leaves_no_json(tmp_path, monkeypatch, module, func):
    stem = str(tmp_path / "m_qatar_s0")
    common.save_result(stem, {"auc": 0.5}, np.zeros(3))

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(getattr(common, module), func, interrupted)
    with pytest.raises(KeyboardInterrupt):
        common.save_result(stem, {"auc": 0.9}, np.ones(3))
    assert not (tmp_path / "m_qatar_s0.json").exists()
    assert np.load(stem + "_scores.npy").shape == (3,)
