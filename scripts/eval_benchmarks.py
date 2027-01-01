#!/usr/bin/env python3
"""Standardized 3D hand reconstruction and detection benchmark evaluator for SHaRe.

Evaluates standardized clip `.npz` directories using the exact SHaRe paper protocol
(`share.metrics`: same-handedness 2D box IoU > 0.05 matching, pooled Abs-MPJPE, penalized Abs-p
with missed hands placed at (0, 0, 0.5) m, non-wrist RR-MPJPE, PA-MPJPE, Root-Z MAE, and F1).

Supports both:
  1. Live inference + scoring (`--ckpt ... --data-dir ...`), and
  2. Offline scoring of pre-saved predictions (`--pred-dir ... --data-dir ...`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from share.backbones import (
    PrecomputedStereoFrontend,
    add_depth_frontend_args,
    build_frontend_kwargs_from_args,
    build_stereo_frontend,
)
from share.metrics import score_clip_stats, summarize_stats
from share.clip_io import load_clip_images, read_prediction, save_predictions
from share.runner import SUPPORTED_MODES, SHaReRunner


def _resolve_precomputed_for_clip(precomputed_dir: Path, clip_stem: str, n_clips: int = 1) -> Path:
    if precomputed_dir.is_file():
        if int(n_clips) > 1:
            raise ValueError(
                f"Single precomputed file {precomputed_dir} cannot be shared across {n_clips} clips; "
                "pass a directory containing one <clip_stem>.npz/.npy (or <clip_stem>/) per clip."
            )
        return precomputed_dir
    candidates = [
        precomputed_dir / f"{clip_stem}.npz",
        precomputed_dir / f"{clip_stem}.npy",
        precomputed_dir / clip_stem,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No precomputed depth/disparity map found for clip {clip_stem!r} under {precomputed_dir}."
    )


def evaluate_npz_directory(
    runner: Optional[SHaReRunner],
    data_dir: Path,
    modes: Sequence[str] = ("clean",),
    batch_size: int = 16,
    pres_thr: float = 0.5,
    rectify_stereo: bool = False,
    force_t1_bypass: bool = False,
    clip_filter: Optional[Sequence[str]] = None,
    pred_dir: Optional[Path] = None,
    precomputed_dir: Optional[Path] = None,
    precomputed_kind: str = "auto",
    precomputed_mono_depth: bool = False,
    precomputed_in_orig_frame: bool = False,
    save_pred_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Evaluate SHaRe (live or pre-saved predictions) across standardized clip `.npz` files."""
    if runner is None and pred_dir is None:
        raise ValueError("Provide either `runner` (live inference) or `pred_dir` (pre-saved predictions).")

    npz_files = sorted(data_dir.glob("*.npz"))
    if clip_filter is not None:
        allow = set(clip_filter)
        npz_files = [p for p in npz_files if p.stem in allow or p.name in allow]
    if not npz_files:
        raise FileNotFoundError(f"No .npz clip files found under {data_dir}")

    if pred_dir is not None and save_pred_dir is not None:
        raise ValueError("save_pred_dir requires live inference, not pred_dir")
    eval_modes = ["saved_predictions"] if pred_dir is not None else list(modes)
    results: Dict[str, object] = {"data_dir": str(data_dir), "n_clips": len(npz_files),
                                  "pres_thr": pres_thr, "modes": {}}

    for mode in eval_modes:
        total_stats = Counter()
        per_clip: Dict[str, Dict[str, Optional[float]]] = {}
        t_start = time.perf_counter()
        n_frames_tot = 0

        for npz_p in npz_files:
            with np.load(str(npz_p), allow_pickle=False) as z:
                if "gt_joints_l" not in z or "gt_valid" not in z:
                    raise KeyError(
                        f"Clip {npz_p} is missing required ground-truth keys ('gt_joints_l', 'gt_valid')."
                    )
                K_l = np.asarray(z["K_l"], dtype=np.float32)
                gt_j = np.asarray(z["gt_joints_l"], dtype=np.float32)
                gt_v = np.asarray(z["gt_valid"])
                ts_ns = np.asarray(z["timestamp_ns"]) if "timestamp_ns" in z else None

                if pred_dir is not None:
                    p_path = pred_dir / npz_p.name
                    if not p_path.is_file():
                        raise FileNotFoundError(f"Missing prediction file for {npz_p.name}: {p_path}")
                    pred_j, pred_score = read_prediction(
                        p_path, ts_ns, z["source_frame"] if "source_frame" in z else None
                    )
                    n_frames_tot += len(pred_j)
                else:
                    assert runner is not None
                    left_rgb, right_rgb = load_clip_images(z)
                    K_r = np.asarray(z["K_r"], dtype=np.float32) if "K_r" in z else None
                    T_r2l = np.asarray(z["T_r2l"], dtype=np.float32) if "T_r2l" in z else None
                    fps = float(np.asarray(z["fps"]).item()) if "fps" in z else 30.0

                    if precomputed_dir is not None:
                        if mode in ("clean", "auto") or precomputed_mono_depth:
                            src_p = _resolve_precomputed_for_clip(precomputed_dir, npz_p.stem, n_clips=len(npz_files))
                            runner.set_stereo_frontend(
                                PrecomputedStereoFrontend(
                                    source_path=src_p,
                                    value_kind=precomputed_kind,
                                    mono_depth=precomputed_mono_depth,
                                    in_unrectified_frame=precomputed_in_orig_frame,
                                    device=runner.device,
                                )
                            )
                        else:
                            runner.set_stereo_frontend(None)

                    pred = runner.predict_clip(
                        left_rgb=left_rgb,
                        right_rgb=right_rgb,
                        K_l=K_l,
                        K_r=K_r,
                        T_r2l=T_r2l,
                        mode=mode,
                        batch_size=batch_size,
                        pres_thr=pres_thr,
                        timestamp_ns=ts_ns,
                        fps=fps,
                        rectify_stereo=rectify_stereo,
                        force_t1_bypass=force_t1_bypass,
                    )
                    pred_j = pred["joints_op21"]
                    pred_score = pred["score"]
                    if save_pred_dir is not None:
                        target = save_pred_dir / mode if len(eval_modes) > 1 else save_pred_dir
                        save_predictions(target / npz_p.name, pred, timestamp_ns=ts_ns,
                                         source_frame=z["source_frame"] if "source_frame" in z else None)
                    n_frames_tot += len(left_rgb)

            c_stats = score_clip_stats(pred_j, gt_j, gt_v, pred_score, K_l, pres_thr=pres_thr, timestamp_ns=ts_ns)
            total_stats.update(c_stats)
            per_clip[npz_p.stem] = summarize_stats(c_stats)

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        agg = summarize_stats(total_stats, n_clips=len(per_clip))
        agg["wall_fps"] = float(n_frames_tot / elapsed)
        results["modes"][mode] = {"aggregate": agg, "per_clip": per_clip}

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SHaRe across standardized benchmark .npz directories.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of standardized benchmark clip .npz files")
    parser.add_argument("--ckpt", type=Path, default=None, help="SHaRe checkpoint path for live inference")
    parser.add_argument("--pred-dir", type=Path, default=None, help="Optional directory of pre-saved prediction .npz files")
    parser.add_argument("--mano-dir", type=Path, default=Path("assets/mano"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dinov3-repo", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    add_depth_frontend_args(parser, default_backend=None)
    parser.add_argument("--modes", nargs="+", default=["clean", "mono_left"], choices=list(SUPPORTED_MODES))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pres-thr", type=float, default=0.5)
    parser.add_argument("--rectify-stereo", action="store_true")
    parser.add_argument("--force-t1-bypass", action="store_true")
    parser.add_argument("--save-pred-dir", type=Path, default=None, help="Save live per-clip predictions (one subdirectory per mode when evaluating multiple modes)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if (args.ckpt is None) == (args.pred_dir is None):
        raise ValueError("Specify exactly one of --ckpt (live inference) or --pred-dir (score saved predictions).")

    runner: Optional[SHaReRunner] = None
    precomputed_dir: Optional[Path] = None
    if args.ckpt is not None:
        runner = SHaReRunner(
            ckpt_path=args.ckpt,
            mano_dir=args.mano_dir,
            device=args.device,
            config_path=args.config,
            dino_ckpt=args.dino_ckpt,
            dinov3_repo=args.dinov3_repo,
            stereo_backend="none",
        )
        eff_backend = (
            args.backend if args.backend is not None else str(runner.cfg.get("stereo_backend", "stereovit"))
        )
        is_precomputed = str(eff_backend).strip().lower() == "precomputed"
        if is_precomputed:
            if args.precomputed_path is None:
                raise ValueError("--precomputed-path is required when backend is 'precomputed'")
            precomputed_dir = args.precomputed_path
        else:
            kw = build_frontend_kwargs_from_args(args, backend=eff_backend)
            kw.setdefault("device", runner.device)
            if str(eff_backend).strip().lower() in ("stereovit", "stereovit_gray"):
                ssz = tuple(int(x) for x in runner.cfg.get("stereo_size", [448, 560]))
                kw.setdefault("stereo_size", ssz)
                kw.setdefault("stereo_gray", bool(runner.cfg.get("stereo_gray", True)))
            runner.set_stereo_frontend(build_stereo_frontend(eff_backend, **kw))

    res = evaluate_npz_directory(
        runner=runner,
        data_dir=args.data_dir,
        modes=args.modes,
        batch_size=args.batch_size,
        pres_thr=args.pres_thr,
        rectify_stereo=args.rectify_stereo,
        force_t1_bypass=args.force_t1_bypass,
        pred_dir=args.pred_dir,
        precomputed_dir=precomputed_dir,
        precomputed_kind=args.precomputed_kind,
        precomputed_mono_depth=args.precomputed_mono_depth,
        precomputed_in_orig_frame=args.precomputed_in_orig_frame,
        save_pred_dir=args.save_pred_dir,
    )
    print(json.dumps({m: v["aggregate"] for m, v in res["modes"].items()}, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
