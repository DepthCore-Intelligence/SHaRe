import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from share.clip_io import load_clip_images, read_prediction


def jpeg_view(frames):
    chunks = []
    for frame in frames:
        b = io.BytesIO()
        Image.fromarray(frame).save(b, format="JPEG")
        chunks.append(b.getvalue())
    return np.frombuffer(b"".join(chunks), dtype=np.uint8), np.array([0] + list(np.cumsum([len(c) for c in chunks])), dtype=np.int64)


def make_clip(path):
    n = 3
    images = np.stack([np.full((8, 10, 3), i * 70, np.uint8) for i in range(n)])
    buf, offsets = jpeg_view(images)
    K = np.array([[20, 0, 5], [0, 20, 4], [0, 0, 1]], np.float32)
    T = np.eye(4, dtype=np.float32)
    T[0, 3] = 0.065
    gt = np.random.default_rng(4).normal(0, 0.02, (n, 2, 21, 3)).astype(np.float32)
    gt[..., 2] += 0.6
    np.savez(path, left_jpeg=buf, left_offset=offsets, right_jpeg=buf, right_offset=offsets,
             K_l=K, K_r=K, T_r2l=T, gt_joints_l=gt, gt_valid=np.ones((n, 2), bool),
             timestamp_ns=np.arange(n, dtype=np.int64) * 33333333, source_frame=np.arange(n) + 9)
    return gt


def test_packed_and_decoded_views_and_limit(tmp_path, monkeypatch):
    path = tmp_path / "sample.npz"
    make_clip(path)
    orig = Image.open
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)
    monkeypatch.setattr(Image, "open", counted)
    with np.load(path, allow_pickle=False) as clip:
        left, right = load_clip_images(clip, max_frames=2)
    assert left.shape == right.shape == (2, 8, 10, 3) and len(calls) == 4
    assert np.array_equal(left, right)
    assert np.array_equal(load_clip_images({"left_rgb": left}, 1)[0], left[:1])
    with pytest.raises(ValueError, match="offset"):
        load_clip_images({"left_jpeg": np.ones(3, np.uint8), "left_offset": np.array([0, 4])})


class FakeRunner:
    cfg = {"stereo_backend": "none"}
    device = "cpu"
    stereo_backend_name = "none"
    def __init__(self, *args, **kwargs):
        pass
    def set_stereo_frontend(self, frontend):
        pass
    def predict_clip(self, **kwargs):
        n = len(kwargs["left_rgb"])
        return {"joints_op21": np.zeros((n, 2, 21, 3), np.float32), "score": np.ones((n, 2), np.float32), "valid": np.ones((n, 2), bool)}


def test_generic_live_save_and_offline_no_decode(tmp_path, monkeypatch):
    from scripts import eval_benchmarks as module
    data, out = tmp_path / "data", tmp_path / "pred"
    data.mkdir()
    make_clip(data / "ep.npz")
    module.evaluate_npz_directory(FakeRunner(), data, modes=["clean"], save_pred_dir=out)
    with np.load(out / "ep.npz", allow_pickle=False) as pred:
        assert pred["joints_op21"].shape[0] == 3
        assert np.array_equal(pred["timestamp_ns"], np.arange(3) * 33333333)
        assert np.array_equal(pred["source_frame"], np.arange(3) + 9)
    monkeypatch.setattr(module, "load_clip_images", lambda *_a, **_k: pytest.fail("offline scoring decoded RGB"))
    result = module.evaluate_npz_directory(None, data, pred_dir=out)
    assert result["n_clips"] == 1


def test_inference_cli_packed_max_frames_and_save(tmp_path, monkeypatch):
    from scripts import infer_video as module
    data = tmp_path / "episode.npz"
    make_clip(data)
    monkeypatch.setattr(module, "SHaReRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", ["infer_video.py", "--ckpt", "dummy", "--clip-npz", str(data), "--max-frames", "2", "--save-pred-dir", str(tmp_path / "out")])
    module.main()
    with np.load(tmp_path / "out" / "episode.npz") as pred:
        assert len(pred["score"]) == len(pred["timestamp_ns"]) == 2
        assert pred["source_frame"].tolist() == [9, 10]


def make_split(root, frames=3):
    episodes = [{"episode_id": f"episode_{i:032x}", "frames": frames} for i in range(2)]
    (root / "val_glove_split.json").write_text(json.dumps({"n_episodes": len(episodes), "episodes": episodes}))
    return episodes


def test_val_glove_cli_parent_and_offline(tmp_path, monkeypatch):
    from benchmarks.val_glove import eval_val_glove as module
    parent, out = tmp_path / "dataset", tmp_path / "pred"
    data = parent / "val_glove"
    data.mkdir(parents=True)
    episodes = make_split(parent)
    make_clip(data / f"{episodes[0]['episode_id']}.npz")
    monkeypatch.setattr(module, "SHaReRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", ["eval_val_glove.py", "--data-dir", str(parent), "--allow-partial", "--ckpt", "model-dir", "--backend", "none", "--save-pred-dir", str(out)])
    module.main()
    pred_path = out / f"{episodes[0]['episode_id']}.npz"
    with np.load(pred_path) as pred:
        assert len(pred["timestamp_ns"]) == 3
    monkeypatch.setattr(module, "load_clip_images", lambda *_a, **_k: pytest.fail("offline scoring decoded RGB"))
    monkeypatch.setattr(sys, "argv", ["eval_val_glove.py", "--data-dir", str(data), "--allow-partial", "--pred-dir", str(out)])
    module.main()


def test_backend_swap_accepts_glove_download_root_and_saves(tmp_path, monkeypatch):
    from scripts import eval_backend_swap as module

    data = tmp_path / "val_glove"
    data.mkdir()
    filename = make_split(tmp_path)[0]["episode_id"] + ".npz"
    make_clip(data / filename)
    out = tmp_path / "out"
    monkeypatch.setattr(module, "SHaReRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", [
        "eval_backend_swap", "--dataset", "val_glove", "--allow-partial", "--data-dir", str(tmp_path),
        "--backend", "none", "--ckpt", "model-dir", "--device", "cpu", "--save-pred-dir", str(out),
    ])
    module.main()
    assert (out / "none" / filename).is_file()


def test_read_prediction_checks_alignment(tmp_path):
    path = tmp_path / "clip.npz"
    np.savez(path, joints_op21=np.zeros((2, 2, 21, 3)), valid=np.ones((2, 2), bool),
             timestamp_ns=[0, 10], source_frame=[0, 2])
    with pytest.raises(ValueError, match="timestamps differ"):
        read_prediction(path, [0, 11])
    with pytest.raises(ValueError, match="frame indices differ"):
        read_prediction(path, [0, 10], [0, 1])
    joints, valid = read_prediction(path, [0, 10], [0, 2])
    assert len(joints) == 2 and valid.all()


def test_glove_rejects_truncated_full_split_before_loading_weights(tmp_path, monkeypatch):
    from benchmarks.val_glove import eval_val_glove

    episodes = make_split(tmp_path)
    for ep in episodes:
        clip = ep["episode_id"]
        np.savez(tmp_path / f"{clip}.npz", gt_joints_l=np.zeros((1, 2, 21, 3)))
    monkeypatch.setattr(sys, "argv", ["eval_val_glove", "--data-dir", str(tmp_path), "--ckpt", "dummy"])
    with pytest.raises(ValueError, match="wrong frame count"):
        eval_val_glove.main()


def test_split_is_read_from_dataset_or_explicit_path(tmp_path):
    from benchmarks.val_glove.eval_val_glove import load_val_glove_split

    with pytest.raises(FileNotFoundError, match="huggingface.co"):
        load_val_glove_split(tmp_path)
    episodes = make_split(tmp_path)
    assert load_val_glove_split(tmp_path) == episodes
    assert load_val_glove_split(tmp_path / "val_glove") == episodes
    path = (tmp_path / "val_glove_split.json").rename(tmp_path / "custom.json")
    assert load_val_glove_split(tmp_path, path) == episodes
    path.write_text(json.dumps({"n_episodes": 2, "episodes": [episodes[0], episodes[0]]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_val_glove_split(tmp_path, path)
