#!/usr/bin/env python3
"""Run SHaRe or score saved hand poses on Human-1M Glove."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, TypedDict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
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

SPLIT_FILENAME = "val_glove_split.json"


class Episode(TypedDict):
    episode_id: str
    frames: int


def load_val_glove_split(data_dir: Path, split_path: Optional[Path] = None) -> List[Episode]:
    """Read the episode manifest distributed with the Hugging Face dataset."""
    if split_path is None:
        split_path = data_dir / SPLIT_FILENAME
        if not split_path.is_file() and data_dir.name == "val_glove":
            split_path = data_dir.parent / SPLIT_FILENAME
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Missing {split_path}. Download {SPLIT_FILENAME} from "
            "https://huggingface.co/datasets/WalkerCH/Human-1M-Glove or pass --split-json."
        )
    payload = json.loads(split_path.read_text())
    episodes = payload["episodes"]
    if not episodes or payload["n_episodes"] != len(episodes):
        raise ValueError(f"Invalid episode count in {split_path}")
    seen = set()
    for ep in episodes:
        name = ep["episode_id"]
        if not re.fullmatch(r"episode_[0-9a-f]{32}", name) or name in seen:
            raise ValueError(f"Invalid or duplicate episode ID in {split_path}")
        seen.add(name)
        if type(ep["frames"]) is not int or ep["frames"] <= 0:
            raise ValueError(f"Invalid frame count for {name}")
    return episodes


def resolve_episode_files(data_dir: Path, episodes: List[Episode], allow_partial: bool = False) -> Dict[str, Path]:
    """Resolve episodes from a dataset checkout or its val_glove folder."""
    if (data_dir / "val_glove").is_dir():
        data_dir = data_dir / "val_glove"
    found = {}
    for ep in episodes:
        name = ep["episode_id"]
        path = data_dir / f"{name}.npz"
        if not path.is_file():
            path = data_dir / (name.removeprefix("episode_") + ".npz")
        if not path.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing {name}.npz in {data_dir}. Use --allow-partial for a subset.")
        if not allow_partial:
            with np.load(path, allow_pickle=False) as clip:
                count = len(clip["gt_joints_l"])
            if count != ep["frames"]:
                raise ValueError(f"{path.name}: wrong frame count (expected {ep['frames']}, got {count})")
        found[name] = path
    if not found:
        raise FileNotFoundError(f"No val_glove episode .npz files found under {data_dir}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SHaRe on Human-1M Glove.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Hugging Face download root or its val_glove directory")
    parser.add_argument("--split-json", type=Path, help="Override the episode manifest from the dataset")
    parser.add_argument("--allow-partial", action="store_true", help="Evaluate a subset of the split")

    # Live SHaRe inference
    parser.add_argument("--ckpt", type=Path, default=None, help="SHaRe checkpoint path for live inference")
    parser.add_argument("--mano-dir", type=Path, default=Path("assets/mano"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dinov3-repo", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    add_depth_frontend_args(parser, default_backend=None)
    parser.add_argument("--mode", type=str, default="clean", choices=list(SUPPORTED_MODES))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pres-thr", type=float, default=0.5)
    parser.add_argument("--rectify-stereo", action="store_true")
    parser.add_argument("--force-t1-bypass", action="store_true")

    # Score saved predictions
    parser.add_argument("--pred-dir", type=Path, default=None, help="Directory with saved episode_<hex32>.npz predictions")
    parser.add_argument("--save-pred-dir", type=Path, default=None, help="Save live predictions as episode_<hex>.npz")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if (args.ckpt is None) == (args.pred_dir is None):
        raise ValueError("Specify exactly one of --ckpt (live SHaRe inference) or --pred-dir (score saved predictions).")

    if args.pred_dir is not None and args.save_pred_dir is not None:
        raise ValueError("--save-pred-dir requires live inference, not --pred-dir")
    episodes = load_val_glove_split(args.data_dir, args.split_json)
    ep_files = resolve_episode_files(args.data_dir, episodes, allow_partial=args.allow_partial)

    runner: Optional[SHaReRunner] = None
    is_precomputed = False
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
        else:
            kw = build_frontend_kwargs_from_args(args, backend=eff_backend)
            kw.setdefault("device", runner.device)
            if str(eff_backend).strip().lower() in ("stereovit", "stereovit_gray"):
                ssz = tuple(int(x) for x in runner.cfg.get("stereo_size", [448, 560]))
                kw.setdefault("stereo_size", ssz)
                kw.setdefault("stereo_gray", bool(runner.cfg.get("stereo_gray", True)))
            runner.set_stereo_frontend(build_stereo_frontend(eff_backend, **kw))

    total_stats = Counter()
    per_ep: Dict[str, Dict[str, Optional[float]]] = {}
    t0 = time.perf_counter()
    n_frames = 0

    for ep_id, gt_path in ep_files.items():
        hex32 = ep_id.removeprefix("episode_")
        with np.load(str(gt_path), allow_pickle=False) as z:
            K_l = np.asarray(z["K_l"], dtype=np.float32)
            gt_j = np.asarray(z["gt_joints_l"], dtype=np.float32)
            gt_v = np.asarray(z["gt_valid"])
            ts_ns = np.asarray(z["timestamp_ns"]) if "timestamp_ns" in z else None

            if args.pred_dir is not None:
                p_path = next(
                    (
                        p
                        for p in (
                            args.pred_dir / f"{ep_id}.npz",
                            args.pred_dir / f"{hex32}.npz",
                            args.pred_dir / gt_path.name,
                        )
                        if p.is_file()
                    ),
                    None,
                )
                if p_path is None:
                    raise FileNotFoundError(
                        f"Missing prediction file for {ep_id} under {args.pred_dir} "
                        f"(expected {ep_id}.npz or {hex32}.npz)"
                    )
                pred_j, pred_score = read_prediction(
                    p_path, ts_ns, z["source_frame"] if "source_frame" in z else None
                )
                n_frames += len(pred_j)
            else:
                assert runner is not None
                left_rgb, right_rgb = load_clip_images(z)
                K_r = np.asarray(z["K_r"], dtype=np.float32) if "K_r" in z else None
                T_r2l = np.asarray(z["T_r2l"], dtype=np.float32) if "T_r2l" in z else None
                fps = float(np.asarray(z["fps"]).item()) if "fps" in z else 30.0

                if is_precomputed:
                    if args.mode in ("clean", "auto") or args.precomputed_mono_depth:
                        if args.precomputed_path is None:
                            raise ValueError("--precomputed-path is required for --backend precomputed")
                        if args.precomputed_path.is_file():
                            if len(ep_files) > 1:
                                raise ValueError(
                                    f"Single precomputed file {args.precomputed_path} cannot be shared across "
                                    f"{len(ep_files)} episodes; pass a directory with one file per episode."
                                )
                            cand = args.precomputed_path
                        else:
                            cand = next(
                                (
                                    p
                                    for p in (
                                        args.precomputed_path / f"{ep_id}.npz",
                                        args.precomputed_path / f"{ep_id}.npy",
                                        args.precomputed_path / ep_id,
                                        args.precomputed_path / f"{hex32}.npz",
                                        args.precomputed_path / f"{hex32}.npy",
                                        args.precomputed_path / hex32,
                                    )
                                    if p.exists()
                                ),
                                None,
                            )
                        if cand is None:
                            raise FileNotFoundError(
                                f"Missing precomputed depth/disparity map for {ep_id} in {args.precomputed_path}"
                            )
                        runner.set_stereo_frontend(
                            PrecomputedStereoFrontend(
                                source_path=cand,
                                value_kind=args.precomputed_kind,
                                mono_depth=args.precomputed_mono_depth,
                                in_unrectified_frame=args.precomputed_in_orig_frame,
                                device=args.device,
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
                    mode=args.mode,
                    batch_size=args.batch_size,
                    pres_thr=args.pres_thr,
                    timestamp_ns=ts_ns,
                    fps=fps,
                    rectify_stereo=args.rectify_stereo,
                    force_t1_bypass=args.force_t1_bypass,
                )
                pred_j = pred["joints_op21"]
                pred_score = pred["score"]
                if args.save_pred_dir is not None:
                    save_predictions(args.save_pred_dir / f"{ep_id}.npz", pred, timestamp_ns=ts_ns,
                                     source_frame=z["source_frame"] if "source_frame" in z else None)
                n_frames += len(left_rgb)

        c_stats = score_clip_stats(pred_j, gt_j, gt_v, pred_score, K_l, pres_thr=args.pres_thr, timestamp_ns=ts_ns)
        total_stats.update(c_stats)
        per_ep[ep_id] = summarize_stats(c_stats)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    agg = summarize_stats(total_stats, n_clips=len(per_ep))
    agg["wall_fps"] = float(n_frames / elapsed)

    resolved_backend = (
        "saved_predictions"
        if args.ckpt is None
        else ("precomputed" if is_precomputed else runner.stereo_backend_name)
    )
    summary = {
        "benchmark": "val_glove",
        "upstream_dataset": "NVIDIA Human-1M (CC BY 4.0)",
        "mode": args.mode if args.ckpt is not None else "saved_predictions",
        "backend": resolved_backend,
        "pres_thr": args.pres_thr,
        "partial": len(per_ep) < len(episodes),
        "aggregate": agg,
        "per_episode": per_ep,
    }

    def _fmt(key: str) -> str:
        val = agg.get(key)
        return "nan" if val is None else f"{float(val):.2f}"

    print(
        f"[val_glove] {agg['n_clips']}/{len(episodes)} episodes | "
        f"Abs={_fmt('abs_mpjpe_mm')} mm | Abs-p={_fmt('abs_p_mm')} mm | "
        f"RR={_fmt('rr_mpjpe_mm')} mm | PA={_fmt('pa_mpjpe_mm')} mm | "
        f"Root-Z={_fmt('root_z_mae_mm')} mm | F1={_fmt('f1_pct')}%"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2))
        print(f"[val_glove] Saved results -> {args.out_json}")


if __name__ == "__main__":
    main()
