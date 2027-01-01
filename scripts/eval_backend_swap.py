#!/usr/bin/env python3
"""Zero-retrain depth backend swap evaluation for SHaRe.

Evaluates a single frozen SHaRe checkpoint while hot-swapping external depth frontends:
  - `stereovit` (default stereo matcher)
  - `fast_foundationstereo` (NVIDIA Fast-FoundationStereo)
  - `s2m2` (S2M2 XL)
  - `depthpro2_mono` (Apple Depth Pro 2-L, strict single-camera metric depth)
  - `precomputed` (user-supplied disparity or metric depth `.npy`/`.npz` maps)
  - `none` (monocular fallback or depth-free sparse-stereo checkpoints)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.val_glove.eval_val_glove import load_val_glove_split, resolve_episode_files
from scripts.eval_benchmarks import evaluate_npz_directory
from share.backbones import (
    add_depth_frontend_args,
    build_frontend_kwargs_from_args,
    build_stereo_frontend,
)
from share.runner import SUPPORTED_MODES, SHaReRunner

SUPPORTED_DATASETS = ("show3d", "hot3d", "egodemo_pro", "egodemo_std", "val_glove", "custom")
SWAP_BACKENDS = ("stereovit", "stereovit_gray", "fast_foundationstereo", "s2m2", "depthpro2_mono", "precomputed", "none")


def _format_markdown_summary(results_by_backend: Dict[str, Dict[str, Any]], mode: str = "clean") -> str:
    lines = [
        "| Depth Backend | Dataset | Mode | Abs (mm) ↓ | Abs-p (mm) ↓ | RR (mm) ↓ | PA (mm) ↓ | Root-Z (mm) ↓ | F1 (%) ↑ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bname, res in results_by_backend.items():
        agg = res["modes"][mode]["aggregate"]

        def _fmt(key: str) -> str:
            val = agg.get(key)
            return "—" if val is None else f"{float(val):.2f}"

        lines.append(
            f"| `{bname}` | {res['dataset']} | {mode} "
            f"| {_fmt('abs_mpjpe_mm')} | {_fmt('abs_p_mm')} | {_fmt('rr_mpjpe_mm')} "
            f"| {_fmt('pa_mpjpe_mm')} | {_fmt('root_z_mae_mm')} | {_fmt('f1_pct')} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="SHaRe zero-retrain interchangeable depth backend evaluation.")
    parser.add_argument("--ckpt", type=Path, required=True, help="SHaRe model directory or model.safetensors file")
    parser.add_argument("--mano-dir", type=Path, default=Path("assets/mano"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dinov3-repo", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--dataset", type=str, default="show3d", choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of standardized benchmark clip .npz files")
    add_depth_frontend_args(parser, default_backend=None)
    parser.add_argument(
        "--compare-backends",
        nargs="+",
        default=None,
        choices=SWAP_BACKENDS,
        help="Optional list of depth backends to evaluate sequentially with the same frozen weights",
    )
    parser.add_argument("--modes", nargs="+", default=["clean"], choices=list(SUPPORTED_MODES))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pres-thr", type=float, default=0.5)
    parser.add_argument("--rectify-stereo", action="store_true")
    parser.add_argument("--force-t1-bypass", action="store_true")
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Evaluate a subset of Human-1M Glove",
    )
    parser.add_argument("--save-pred-dir", type=Path, help="Save per-clip predictions under one directory per backend")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    partial_split = False
    if args.dataset == "val_glove":
        episodes = load_val_glove_split(args.data_dir)
        ep_map = resolve_episode_files(args.data_dir, episodes, allow_partial=bool(args.allow_partial or args.max_clips > 0))
        npz_files = list(ep_map.values())
        if args.max_clips > 0:
            npz_files = npz_files[: args.max_clips]
        partial_split = len(npz_files) < len(episodes)
    else:
        npz_files = sorted(args.data_dir.glob("*.npz"))
        if args.max_clips > 0:
            partial_split = args.max_clips < len(npz_files)
            npz_files = npz_files[: args.max_clips]
        if not npz_files:
            raise FileNotFoundError(f"No .npz clips found in {args.data_dir}")
    clip_filter = [p.stem for p in npz_files]

    runner = SHaReRunner(
        ckpt_path=args.ckpt,
        mano_dir=args.mano_dir,
        device=args.device,
        config_path=args.config,
        dino_ckpt=args.dino_ckpt,
        dinov3_repo=args.dinov3_repo,
        stereo_backend="none",
    )

    if args.compare_backends:
        backends: List[str] = list(args.compare_backends)
    elif args.backend is not None:
        backends = [args.backend]
    else:
        backends = [str(runner.cfg.get("stereo_backend", "stereovit"))]

    rectify = bool(args.rectify_stereo or args.dataset == "show3d")
    results: Dict[str, Dict[str, Any]] = {}
    for bname in backends:
        print(f"[SHaRe] Evaluating depth backend={bname} on dataset={args.dataset} ...")
        runner.set_stereo_frontend(None)
        precomputed_dir = None
        if bname == "precomputed":
            if args.precomputed_path is None:
                raise ValueError("--precomputed-path is required when evaluating backend='precomputed'")
            precomputed_dir = args.precomputed_path
        else:
            kw = build_frontend_kwargs_from_args(args, backend=bname)
            if bname.lower() in ("stereovit", "stereovit_gray"):
                ssz = tuple(int(x) for x in runner.cfg.get("stereo_size", [448, 560]))
                kw.setdefault("stereo_size", ssz)
                kw.setdefault("stereo_gray", bool(runner.cfg.get("stereo_gray", True)))
            runner.set_stereo_frontend(build_stereo_frontend(bname, **kw))

        eval_res = evaluate_npz_directory(
            runner=runner,
            data_dir=npz_files[0].parent,
            save_pred_dir=args.save_pred_dir / bname if args.save_pred_dir else None,
            modes=args.modes,
            batch_size=args.batch_size,
            pres_thr=args.pres_thr,
            rectify_stereo=rectify,
            force_t1_bypass=args.force_t1_bypass,
            clip_filter=clip_filter,
            precomputed_dir=precomputed_dir,
            precomputed_kind=args.precomputed_kind,
            precomputed_mono_depth=args.precomputed_mono_depth,
            precomputed_in_orig_frame=args.precomputed_in_orig_frame,
        )
        ds_label = f"{args.dataset} (partial)" if partial_split else args.dataset
        results[bname] = {"backend": bname, "dataset": ds_label, "partial": partial_split, **eval_res}

    primary_mode = args.modes[0]
    print("\n" + _format_markdown_summary(results, mode=primary_mode) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2))
        print(f"[SHaRe] Saved results -> {args.out_json}")


if __name__ == "__main__":
    main()
