"""Safe readers for decoded RGB and packed JPEG SHaRe clips."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from PIL import Image


def _read_view(clip: Mapping, view: str, max_frames: int) -> Optional[np.ndarray]:
    rgb_key = f"{view}_rgb"
    jpeg_key, offset_key = f"{view}_jpeg", f"{view}_offset"
    if rgb_key in clip:
        rgb = np.asarray(clip[rgb_key], dtype=np.uint8)
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or not len(rgb):
            raise ValueError(f"{rgb_key} must have shape (N, H, W, 3) with N > 0")
        return rgb[:max_frames] if max_frames > 0 else rgb
    has_jpeg, has_offset = jpeg_key in clip, offset_key in clip
    if not has_jpeg and not has_offset:
        if view == "left":
            raise KeyError("Clip requires left_rgb or left_jpeg with left_offset")
        return None
    if not (has_jpeg and has_offset):
        raise ValueError(f"{view} JPEG data requires both {jpeg_key} and {offset_key}")
    buf, offsets = np.asarray(clip[jpeg_key]), np.asarray(clip[offset_key])
    if buf.ndim != 1 or buf.dtype != np.uint8:
        raise ValueError(f"{jpeg_key} must be a one-dimensional uint8 vector")
    if (offsets.ndim != 1 or len(offsets) < 2 or offsets.dtype.kind not in "iu"
            or int(offsets[0]) != 0 or int(offsets[-1]) != len(buf)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError(f"{offset_key} must contain increasing byte offsets from 0 to the buffer length")
    n = len(offsets) - 1
    if max_frames > 0:
        n = min(n, max_frames)
    frames = []
    for i in range(n):
        with Image.open(io.BytesIO(buf[int(offsets[i]):int(offsets[i + 1])].tobytes())) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    try:
        return np.stack(frames)
    except ValueError as exc:
        raise ValueError(f"{view} JPEG frames have inconsistent dimensions") from exc


def load_clip_images(clip: Mapping, max_frames: int = 0) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode first N RGB frames from an open safe NPZ or a mapping; 0 means all."""
    if max_frames < 0:
        raise ValueError("max_frames must be nonnegative")
    left = _read_view(clip, "left", max_frames)
    right = _read_view(clip, "right", max_frames)
    if right is not None and len(right) != len(left):
        raise ValueError("Left and right clip frame counts differ")
    return left, right


def read_prediction(path: str | Path, timestamps=None, source_frames=None):
    """Reject misaligned saved predictions when both files provide frame identifiers."""
    with np.load(path, allow_pickle=False) as archive:
        for key, expected, label in (("timestamp_ns", timestamps, "timestamps"),
                                     ("source_frame", source_frames, "frame indices")):
            if expected is not None and key in archive and not np.array_equal(archive[key], expected):
                raise ValueError(f"Prediction {label} differ from GT in {path}")
        return archive["joints_op21"], archive["score"] if "score" in archive else archive["valid"]


def save_predictions(path: str | Path, pred: Mapping, timestamp_ns=None, source_frame=None) -> Path:
    """Save interoperable per-clip predictions, including timing when supplied."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {key: np.asarray(pred[key]) for key in ("joints_op21", "score")}
    for key in ("verts", "valid"):
        if key in pred:
            output[key] = np.asarray(pred[key])
    if timestamp_ns is not None:
        output["timestamp_ns"] = np.asarray(timestamp_ns)
    if source_frame is not None:
        output["source_frame"] = np.asarray(source_frame)
    np.savez_compressed(path, **output)
    return path
