#!/usr/bin/env python3
"""Run SHaRe 3D hand reconstruction on stereo, sparse-stereo, or monocular video.

Examples:
    # Calibrated stereo video with default StereoViT frontend
    python scripts/infer_video.py \
        --ckpt checkpoints/dense --mano-dir assets/mano \
        --left-video left.mp4 --right-video right.mp4 --calib calib.json \
        --stereovit-dir /path/to/stereovit-l \
        --out-npz pred.npz --out-video overlay.mp4

    # Depth-free sparse-stereo variant (no external depth estimator)
    python scripts/infer_video.py \
        --ckpt checkpoints/sparse --mano-dir assets/mano \
        --left-video left.mp4 --right-video right.mp4 --calib calib.json \
        --backend none --out-npz pred_sparse.npz --out-video overlay_sparse.mp4

    # Monocular video using the same dense SHaRe checkpoint
    python scripts/infer_video.py \
        --ckpt checkpoints/dense --mano-dir assets/mano \
        --left-video mono.mp4 --fx 360 --fy 360 --cx 256 --cy 192 \
        --mode mono_left --backend none --out-video overlay_mono.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from share.backbones import add_depth_frontend_args, build_frontend_kwargs_from_args
from share.runner import SUPPORTED_MODES, SHaReRunner, validate_timestamps
from share.clip_io import load_clip_images, save_predictions
from share.visualize import write_overlay_video


def _read_video_rgb(path: Path, max_frames: int = 0) -> Tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max_frames > 0 and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from video: {path}")
    return np.stack(frames, axis=0), fps


def _load_calib(
    calib_path: Optional[Path],
    H: int,
    W: int,
    fx: Optional[float],
    fy: Optional[float],
    cx: Optional[float],
    cy: Optional[float],
    baseline: Optional[float],
    *,
    require_stereo: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load calibration, allowing explicit CLI values to fill missing file fields."""
    data = {}
    if calib_path is not None:
        if calib_path.suffix.lower() == ".npz":
            with np.load(str(calib_path), allow_pickle=False) as z:
                data = {key: np.asarray(z[key]) for key in z.files}
        else:
            data = json.loads(calib_path.read_text())

    if "K_l" in data:
        K_l = np.asarray(data["K_l"], dtype=np.float32)
    else:
        if require_stereo and fx is None:
            raise ValueError("Stereo video requires K_l in --calib or an explicit --fx.")
        fx_v = float(fx) if fx is not None else float(W) * 0.72
        fy_v = float(fy) if fy is not None else fx_v
        cx_v = float(cx) if cx is not None else float(W) * 0.5
        cy_v = float(cy) if cy is not None else float(H) * 0.5
        K_l = np.array([[fx_v, 0.0, cx_v], [0.0, fy_v, cy_v], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_r = np.asarray(data.get("K_r", K_l), dtype=np.float32)

    if "T_r2l" in data:
        T_r2l = np.asarray(data["T_r2l"], dtype=np.float32)
    else:
        baseline_value = data.get("baseline_m", baseline)
        if baseline_value is None:
            if require_stereo:
                raise ValueError("Stereo video requires T_r2l or positive baseline_m in --calib, or an explicit --baseline in metres.")
            baseline_value = 0.065
        baseline_value = float(baseline_value)
        if require_stereo and (not np.isfinite(baseline_value) or baseline_value <= 0):
            raise ValueError("Stereo baseline must be finite and strictly positive in metres.")
        T_r2l = np.eye(4, dtype=np.float32)
        T_r2l[0, 3] = baseline_value
    if require_stereo:
        for name, camera in (("K_l", K_l), ("K_r", K_r)):
            if (camera.ndim not in (2, 3) or camera.shape[-2:] != (3, 3)
                    or not np.isfinite(camera).all()
                    or not (camera[..., 0, 0] > 0).all() or not (camera[..., 1, 1] > 0).all()):
                raise ValueError(f"{name} must contain finite 3x3 intrinsics with positive focal lengths.")
        if (T_r2l.ndim not in (2, 3) or T_r2l.shape[-2:] != (4, 4)
                or not np.isfinite(T_r2l).all()
                or not (np.linalg.norm(T_r2l[..., :3, 3], axis=-1) > 0).all()):
            raise ValueError("T_r2l must contain finite 4x4 transforms with nonzero metric translation.")
    return K_l, K_r, T_r2l


def main() -> None:
    parser = argparse.ArgumentParser(description="SHaRe stereo/monocular video inference and 778v MANO mesh rendering.")
    parser.add_argument("--ckpt", type=Path, required=True, help="SHaRe model directory or model.safetensors file")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override")
    parser.add_argument("--mano-dir", type=Path, default=Path("assets/mano"), help="Directory with MANO_LEFT.pkl & MANO_RIGHT.pkl")
    parser.add_argument("--dino-ckpt", type=Path, default=None, help="Optional base DINOv3-L .pth weights")
    parser.add_argument("--dinov3-repo", type=Path, default=None, help="Optional local facebookresearch/dinov3 repo")
    parser.add_argument("--device", type=str, default="cuda:0")

    # Inputs
    parser.add_argument("--clip-npz", type=Path, default=None, help="Standardized stereo/monocular clip .npz")
    parser.add_argument("--left-video", type=Path, default=None, help="Left (or monocular) RGB video path")
    parser.add_argument("--right-video", type=Path, default=None, help="Optional right RGB video path")
    parser.add_argument("--calib", type=Path, default=None, help="Calibration JSON or NPZ with K_l, K_r, T_r2l")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--baseline", type=float, default=None, help="Positive rectified stereo baseline in metres (if absent from --calib)")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit decoded frames (0 = full video)")

    # Depth frontend & runtime flags
    add_depth_frontend_args(parser, default_backend=None)
    parser.add_argument("--mode", type=str, default="clean", choices=list(SUPPORTED_MODES))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pres-thr", type=float, default=0.5)
    parser.add_argument("--rectify-stereo", action="store_true")
    parser.add_argument("--force-t1-bypass", action="store_true", help="Disable causal temporal refinement")

    # Outputs
    parser.add_argument("--save-pred-dir", type=Path, default=None, help="Save predictions as <input-stem>.npz in this directory")
    parser.add_argument("--out-npz", type=Path, default=None, help="Save predicted joints_op21, verts, valid, score (.npz)")
    parser.add_argument("--out-video", type=Path, default=None, help="Render 778v MANO mesh overlay video (.mp4)")
    parser.add_argument("--alpha", type=float, default=0.72, help="MANO mesh overlay opacity")
    args = parser.parse_args()

    source_frame = None
    if args.clip_npz is not None:
        with np.load(str(args.clip_npz), allow_pickle=False) as z:
            left_rgb, right_rgb = load_clip_images(z, max_frames=args.max_frames)
            K_l = np.asarray(z["K_l"], dtype=np.float32)
            K_r = np.asarray(z["K_r"], dtype=np.float32) if "K_r" in z else None
            T_r2l = np.asarray(z["T_r2l"], dtype=np.float32) if "T_r2l" in z else None
            ts_raw = np.asarray(z["timestamp_ns"]) if "timestamp_ns" in z else None
            if args.max_frames > 0 and ts_raw is not None:
                ts_raw = ts_raw[:args.max_frames]
            ts_ns = validate_timestamps(ts_raw, len(left_rgb)) if ts_raw is not None else None
            source_frame = np.asarray(z["source_frame"])[:len(left_rgb)] if "source_frame" in z else None
            if "fps" in z:
                fps = float(np.asarray(z["fps"]).item())
            elif ts_ns is not None and len(ts_ns) >= 2:
                dts = np.diff(ts_ns)
                pos = dts[dts > 0]
                fps = float(1e9 / np.median(pos)) if len(pos) > 0 else 30.0
            else:
                fps = 30.0
        if args.max_frames > 0:
            left_rgb = left_rgb[: args.max_frames]
            if right_rgb is not None:
                right_rgb = right_rgb[: args.max_frames]
            if K_l.ndim == 3:
                K_l = K_l[: args.max_frames]
            if K_r is not None and K_r.ndim == 3:
                K_r = K_r[: args.max_frames]
            if T_r2l is not None and T_r2l.ndim == 3:
                T_r2l = T_r2l[: args.max_frames]
            if ts_ns is not None:
                ts_ns = ts_ns[: args.max_frames]
    elif args.left_video is not None:
        left_rgb, fps = _read_video_rgb(args.left_video, max_frames=args.max_frames)
        right_rgb = None
        if args.right_video is not None:
            right_rgb, fps_r = _read_video_rgb(args.right_video, max_frames=args.max_frames)
            if abs(fps - fps_r) > 0.5:
                warnings.warn(
                    f"Left video FPS ({fps:.2f}) differs from right video FPS ({fps_r:.2f}); "
                    "verify that both streams are frame-synchronized.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if len(right_rgb) != len(left_rgb):
                warnings.warn(
                    f"Stereo videos decoded {len(left_rgb)} left frames and {len(right_rgb)} right frames; "
                    "truncating to the shorter stream. Verify synchronization and source coverage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            n_min = min(len(left_rgb), len(right_rgb))
            left_rgb, right_rgb = left_rgb[:n_min], right_rgb[:n_min]
        H, W = left_rgb.shape[1:3]
        K_l, K_r, T_r2l = _load_calib(
            args.calib, H, W, args.fx, args.fy, args.cx, args.cy, args.baseline,
            require_stereo=(right_rgb is not None),
        )
        n_frames = len(left_rgb)
        if K_l.ndim == 3:
            if len(K_l) < n_frames:
                raise ValueError(f"Per-frame K_l has {len(K_l)} entries, fewer than {n_frames} video frames.")
            K_l = K_l[:n_frames]
        if right_rgb is None:
            K_r, T_r2l = None, None
        else:
            if K_r.ndim == 3:
                if len(K_r) < n_frames:
                    raise ValueError(f"Per-frame K_r has {len(K_r)} entries, fewer than {n_frames} video frames.")
                K_r = K_r[:n_frames]
            if T_r2l.ndim == 3:
                if len(T_r2l) < n_frames:
                    raise ValueError(f"Per-frame T_r2l has {len(T_r2l)} entries, fewer than {n_frames} video frames.")
                T_r2l = T_r2l[:n_frames]
        ts_ns = None
    else:
        raise ValueError("Provide either --clip-npz or --left-video")

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a finite, positive frame rate.")

    runner = SHaReRunner(
        ckpt_path=args.ckpt,
        mano_dir=args.mano_dir,
        device=args.device,
        config_path=args.config,
        dino_ckpt=args.dino_ckpt,
        dinov3_repo=args.dinov3_repo,
        stereo_backend=args.backend,
        stereo_kwargs=lambda b: build_frontend_kwargs_from_args(args, backend=b),
    )

    t0 = time.perf_counter()
    pred = runner.predict_clip(
        left_rgb=left_rgb,
        right_rgb=right_rgb,
        K_l=K_l,
        K_r=K_r,
        T_r2l=T_r2l,
        mode=args.mode,
        batch_size=args.batch_size,
        pres_thr=args.pres_thr,
        timestamp_ns=ts_ns,
        fps=fps,
        rectify_stereo=args.rectify_stereo,
        force_t1_bypass=args.force_t1_bypass,
    )
    elapsed = max(time.perf_counter() - t0, 1e-6)
    N = len(left_rgb)
    print(
        f"[SHaRe] Processed {N} frames in {elapsed:.2f}s ({N / elapsed:.1f} FPS) | "
        f"backend={runner.stereo_backend_name} mode={args.mode} | "
        f"left_det={100.0 * pred['valid'][:, 0].mean():.1f}% right_det={100.0 * pred['valid'][:, 1].mean():.1f}%"
    )

    if args.out_npz is not None:
        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        save_kw = dict(
            joints_op21=pred["joints_op21"],
            verts=pred["verts"],
            valid=pred["valid"],
            score=pred["score"],
            K_l=K_l,
            fps=np.float32(fps),
        )
        if ts_ns is not None:
            save_kw["timestamp_ns"] = ts_ns
        if source_frame is not None:
            save_kw["source_frame"] = source_frame
        np.savez_compressed(str(args.out_npz), **save_kw)
        print(f"[SHaRe] Saved predictions -> {args.out_npz}")

    if args.save_pred_dir is not None:
        input_path = args.clip_npz if args.clip_npz is not None else args.left_video
        pred_path = args.save_pred_dir / f"{input_path.stem}.npz"
        save_predictions(pred_path, pred, timestamp_ns=ts_ns, source_frame=source_frame)
        print(f"[SHaRe] Saved predictions -> {pred_path}")

    if args.out_video is not None:
        write_overlay_video(
            frames_rgb=left_rgb,
            verts_seq=pred["verts"],
            valid_seq=pred["valid"],
            K_seq=K_l,
            faces_left=runner.faces_left,
            faces_right=runner.faces_right,
            out_path=args.out_video,
            fps=fps,
            alpha=args.alpha,
        )
        print(f"[SHaRe] Rendered 778v MANO overlay video -> {args.out_video}")


if __name__ == "__main__":
    main()
