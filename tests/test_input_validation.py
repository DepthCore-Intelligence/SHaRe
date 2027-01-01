"""Input validation regressions; no model assets or checkpoints required."""
import numpy as np
import pytest

from share.runner import SHaReRunner


def _runner_without_model():
    runner = object.__new__(SHaReRunner)
    runner.stereo_frontend = None
    runner.target_hw = (4, 4)
    return runner


def test_auto_rejects_right_video_with_incomplete_calibration():
    runner = _runner_without_model()
    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    camera = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="requires both K_r and T_r2l"):
        runner.predict_clip(images, images, camera, camera, None, mode="auto")


@pytest.mark.parametrize("timestamps", [np.zeros((2, 1)), np.array([0.0, np.nan]), np.array([0j, 1j])])
def test_rejects_malformed_timestamps_before_inference(timestamps):
    runner = _runner_without_model()
    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    camera = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="timestamp_ns must be a finite numeric array"):
        runner.predict_clip(images, None, camera, None, None, mode="mono_left", timestamp_ns=timestamps)


@pytest.mark.parametrize("left_frames,right_frames", [(3, 2), (2, 3)])
def test_video_cli_warns_before_truncating_stereo(monkeypatch, left_frames, right_frames):
    import sys
    import scripts.infer_video as cli

    streams = ((np.zeros((n, 4, 4, 3), dtype=np.uint8), 30.0) for n in (left_frames, right_frames))
    monkeypatch.setattr(cli, "_read_video_rgb", lambda *args, **kwargs: next(streams))

    class FakeRunner:
        stereo_backend_name = "none"

        def __init__(self, **kwargs):
            pass

        def predict_clip(self, **kwargs):
            assert len(kwargs["left_rgb"]) == len(kwargs["right_rgb"]) == 2
            return {"valid": np.zeros((2, 2), dtype=bool)}

    monkeypatch.setattr(cli, "SHaReRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", [
        "infer_video.py", "--ckpt", "unused.pt", "--left-video", "left.mp4",
        "--right-video", "right.mp4", "--fx", "300", "--baseline", "0.065",
    ])
    with pytest.warns(RuntimeWarning, match=f"Stereo videos decoded {left_frames} left frames and {right_frames} right frames"):
        cli.main()


@pytest.mark.parametrize("ts", [np.array([0, np.inf]), np.array(0), np.array([0, 1, 2])])
def test_npz_cli_rejects_invalid_timing_before_loading_weights(tmp_path, monkeypatch, ts):
    import sys
    import scripts.infer_video as cli

    clip = tmp_path / "clip.npz"
    np.savez(clip, left_rgb=np.zeros((2, 4, 4, 3), dtype=np.uint8), K_l=np.eye(3), timestamp_ns=ts)
    monkeypatch.setattr(sys, "argv", ["infer_video.py", "--ckpt", "unused.pt", "--clip-npz", str(clip)])
    with pytest.raises(ValueError, match="timestamp_ns"):
        cli.main()


def test_summary_keeps_absolute_and_penalized_values_in_paper_order():
    from scripts.eval_backend_swap import _format_markdown_summary

    values = {"abs_p_mm": 14.19, "abs_mpjpe_mm": 13.51}
    result = {"example": {"dataset": "example", "modes": {"clean": {"aggregate": values}}}}
    header, _, row = _format_markdown_summary(result).splitlines()
    assert "| Abs (mm) ↓ | Abs-p (mm) ↓ |" in header
    assert "| 13.51 | 14.19 |" in row


def test_stereo_calibration_requires_explicit_intrinsics_and_baseline(tmp_path):
    from scripts.infer_video import _load_calib

    def load(path=None, fx=None, baseline=None):
        return _load_calib(path, 480, 640, fx, None, None, None, baseline, require_stereo=True)

    with pytest.raises(ValueError, match="K_l.*explicit --fx"):
        load()
    with pytest.raises(ValueError, match="T_r2l.*baseline"):
        load(fx=400)
    with pytest.raises(ValueError, match="strictly positive"):
        load(fx=400, baseline=0)
    k, kr, t = load(fx=400, baseline=0.07)
    assert k[0, 0] == 400 and np.array_equal(k, kr) and t[0, 3] == pytest.approx(0.07)

    import json
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"K_l": k.tolist()}))
    assert load(calib, baseline=0.08)[2][0, 3] == pytest.approx(0.08)
    calib.write_text(json.dumps({"baseline_m": 0.09}))
    assert load(calib, fx=400)[2][0, 3] == pytest.approx(0.09)
    right = k.copy()
    right[0, 2] += 3
    transform = np.eye(4)
    transform[1, 3] = 0.08
    npz = tmp_path / "calib.npz"
    np.savez(npz, K_l=k, K_r=right, T_r2l=transform)
    _, loaded_right, loaded_transform = load(npz)
    assert np.array_equal(loaded_right, right) and np.allclose(loaded_transform, transform)
    np.savez(npz, K_l=k, T_r2l=np.eye(4))
    with pytest.raises(ValueError, match="nonzero metric translation"):
        load(npz)


def test_monocular_video_keeps_intrinsics_defaults():
    from scripts.infer_video import _load_calib

    k, _, _ = _load_calib(None, 480, 640, None, None, None, None, None)
    assert k[0, 0] == pytest.approx(640 * 0.72)
    assert _load_calib(None, 480, 640, None, None, None, None, 0)[2][0, 3] == 0


def test_release_loaders_reject_non_tensor_objects_before_model_setup(tmp_path):
    import pickle
    import torch
    from share.checkpoint import load_share_checkpoint

    path = tmp_path / "unexpected.pt"
    torch.save({"unrelated_object": tmp_path}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_share_checkpoint(None, path)
    with pytest.raises(pickle.UnpicklingError):
        SHaReRunner(path, device="cpu")
