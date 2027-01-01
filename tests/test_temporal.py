import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from share.metrics import TIP_INDICES, score_clip, score_clip_stats, summarize_stats


ROOT = Path(__file__).resolve().parents[1]


def clip_inputs(frames):
    gt = np.zeros((frames, 2, 21, 3))
    gt[..., 2] = 0.5
    gt[..., 0] = np.linspace(-0.04, 0.04, 21)
    gt[..., 1] = np.linspace(-0.06, 0.06, 21)
    return gt.copy(), gt, np.ones(gt.shape[:-1], dtype=bool), np.ones((frames, 2)), np.eye(3)


def test_each_valid_time_has_equal_weight_and_tips_use_only_fingertips():
    pred, gt, mask, score, camera = clip_inputs(6)
    quadratic = 0.5 * np.arange(6) ** 2 / 1000
    pred[:, 0, TIP_INDICES, 0] += quadratic[:, None]
    pred[:, 1, :, 0] += 3 * quadratic[:, None]
    pred[3:, 1, :, 0] = np.nan
    stats = score_clip_stats(pred, gt, mask, score, camera)
    result = summarize_stats(stats)
    # All four center times have the left hand. The first also has the right hand.
    left = 5 / 21
    assert stats["jit_count"] == stats["tip_jit_count"] == 4
    assert result["jitter_mm"] == pytest.approx(((left + 3) / 2 + 3 * left) / 4)
    assert result["tip_jitter_mm"] == pytest.approx(((1 + 3) / 2 + 3) / 4)


@pytest.mark.parametrize("interval", [0, -1, 500_000_001])
def test_gap_splits_runs_and_short_runs_do_not_score(interval):
    pred, gt, mask, score, camera = clip_inputs(9)
    # The first four frames contain a step. Only the last five constant frames qualify.
    pred[2:4, :, :, 0] += 0.1
    ts = np.r_[np.arange(4), 3 + interval + np.arange(5)]
    stats = score_clip_stats(pred, gt, mask, score, camera, timestamp_ns=ts)
    assert stats["jit_count"] == 3
    assert summarize_stats(stats)["jitter_mm"] == 0.0
    assert score_clip(pred, gt, mask, score, camera)["jitter_mm"] > 0
    assert score_clip(*clip_inputs(4))["tip_jitter_mm"] is None


def test_half_second_interval_remains_contiguous():
    ts = np.array([0, 1, 500_000_001, 500_000_002, 500_000_003], dtype=np.int64)
    assert score_clip_stats(*clip_inputs(5), timestamp_ns=ts)["jit_count"] == 3


@pytest.mark.parametrize("ts", [np.array([0, 1]), np.full(5, np.nan), np.array(["a"] * 5)])
def test_invalid_timestamps_are_rejected(ts):
    with pytest.raises(ValueError, match="timestamp_ns"):
        score_clip(*clip_inputs(5), timestamp_ns=ts)


def test_both_offline_entry_points_read_timestamps(tmp_path, monkeypatch):
    pred, gt, mask, score, camera = clip_inputs(6)
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    glove = runpy.run_path(str(ROOT / "benchmarks/val_glove/eval_val_glove.py"))
    episode = {"episode_id": "episode_" + "a" * 32, "frames": len(gt)}
    (gt_dir / "val_glove_split.json").write_text(json.dumps({"n_episodes": 1, "episodes": [episode]}))
    name = episode["episode_id"] + ".npz"
    # Both runs contain three frames. Ignoring these timestamps would give a zero jitter value.
    np.savez(gt_dir / name, gt_joints_l=gt, gt_valid=mask, K_l=camera, timestamp_ns=[0, 1, 2, 0, 1, 2])
    np.savez(pred_dir / name, joints_op21=pred, score=score)
    benchmark = runpy.run_path(str(ROOT / "scripts/eval_benchmarks.py"))
    result = benchmark["evaluate_npz_directory"](None, gt_dir, pred_dir=pred_dir)
    assert result["modes"]["saved_predictions"]["aggregate"]["jitter_mm"] is None

    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["eval_val_glove", "--allow-partial", "--data-dir", str(gt_dir),
                                      "--pred-dir", str(pred_dir), "--out-json", str(output)])
    glove["main"]()
    assert json.loads(output.read_text())["aggregate"]["tip_jitter_mm"] is None
