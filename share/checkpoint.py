"""Checkpoint loading, zero-MANO key filtering, and Hugging Face Hub download helpers for SHaRe."""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Tuple
import warnings

import torch

from share.model import SHaReSystem

SHARE_CHECKPOINT_SCHEMA = "share.checkpoint.v1"
DEFAULT_HF_REPO = "WalkerCH/SHaRe"
DEFAULT_HF_FILENAME = "dense/model.safetensors"

CONFIG_ALLOWLIST: Tuple[str, ...] = (
    "model_name",
    "stereo_backend",
    "stereo_size",
    "stereo_gray",
    "img_h",
    "img_w",
    "grid_h",
    "grid_w",
    "d_model",
    "n_layers",
    "n_heads",
    "dropout",
    "dino_dim",
    "use_multiscale",
    "use_depth_conf_head",
    "depth_conf_soft_floor",
    "use_aux_joints",
    "use_go_eye6",
    "use_surface_sampler",
    "use_right_surface_feat",
    "mono_depth_override",
    "fpn_ch",
    "n_surface_verts",
    "surface_refine_steps",
    "detach_ref_pts",
    "use_point_first",
    "use_kabsch_orient",
    "kabsch_detach",
    "kabsch_blend_residual",
    "prune_kabsch",
    "detach_pf_root",
    "use_causal_pose_smoother",
    "smoother_max_alpha",
    "smoother_max_dt_s",
)


def is_mano_buffer_key(key: str) -> bool:
    """Return True if a state_dict key belongs to MPI MANO template buffers."""
    return key.startswith("mano.") or (".mano." in key)


def strip_mano_keys(state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Remove any MPI MANO geometry buffer keys from a head state_dict."""
    clean: Dict[str, torch.Tensor] = {}
    removed: List[str] = []
    for k, v in state_dict.items():
        if is_mano_buffer_key(k):
            removed.append(k)
        else:
            clean[k] = v
    return clean, removed


def normalize_config(raw_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize a checkpoint or YAML config dict into the canonical SHaRe inference schema."""
    src = dict(raw_cfg or {})
    clean: Dict[str, Any] = {
        "model_name": "share",
        "stereo_backend": "stereovit",
        "stereo_size": [448, 560],
        "stereo_gray": True,
        "img_h": 384,
        "img_w": 512,
        "grid_h": 24,
        "grid_w": 32,
        "d_model": 512,
        "n_layers": 6,
        "n_heads": 8,
        "dropout": 0.05,
        "dino_dim": 1024,
        "use_multiscale": True,
        "use_depth_conf_head": True,
        "depth_conf_soft_floor": -4.6,
        "use_aux_joints": True,
        "use_go_eye6": True,
        "use_surface_sampler": True,
        "use_right_surface_feat": True,
        "fpn_ch": 64,
        "n_surface_verts": 64,
        "surface_refine_steps": 2,
        "detach_ref_pts": False,
        "use_point_first": True,
        "use_kabsch_orient": True,
        "kabsch_detach": True,
        "kabsch_blend_residual": True,
        "prune_kabsch": True,
        "detach_pf_root": True,
        "use_causal_pose_smoother": True,
        "smoother_max_alpha": 0.70,
        "smoother_max_dt_s": 0.08,
    }
    for k in CONFIG_ALLOWLIST:
        if k in src and src[k] is not None:
            clean[k] = src[k]
    if "stereo_backend" not in src and "stereo_backbone" in src:
        sb = str(src["stereo_backbone"]).lower()
        clean["stereo_backend"] = "stereovit" if sb in ("stereovit_gray", "stereovit") else sb
    if str(clean["stereo_backend"]).lower() == "stereovit_gray":
        clean["stereo_backend"] = "stereovit"
    return clean


def _is_optional_dino_key(key: str) -> bool:
    """Return True for auxiliary DINOv3 buffers not required during SHaRe inference."""
    return key.endswith("mask_token") or ("rope_embed" in key)


def read_share_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Read a public safetensors checkpoint or a trusted legacy PyTorch checkpoint.

    A directory resolves to ``model.safetensors``. Safetensors configuration is
    read from embedded ``config`` metadata or the sibling ``config.json``; if
    both exist they must agree after normalization.
    """
    checkpoint_path = Path(path)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "model.safetensors"
    if checkpoint_path.suffix.lower() != ".safetensors":
        return torch.load(str(checkpoint_path), map_location=map_location, weights_only=True)

    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    if metadata.get("format", "pt") != "pt":
        raise ValueError("Unsupported safetensors format; expected format='pt'.")

    def parse_config(raw: str, source: str) -> Dict[str, Any]:
        try:
            cfg = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid SHaRe config JSON in {source}.") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"SHaRe config in {source} must be a JSON object.")
        return cfg

    embedded = parse_config(metadata["config"], "safetensors metadata") if "config" in metadata else None
    config_path = checkpoint_path.parent / "config.json"
    sibling = parse_config(config_path.read_text(), str(config_path)) if config_path.is_file() else None
    if embedded is None and sibling is None:
        raise ValueError(f"No SHaRe config in metadata or sibling config.json for {checkpoint_path}.")
    if embedded is not None and sibling is not None and normalize_config(embedded) != normalize_config(sibling):
        raise ValueError(f"Embedded SHaRe config disagrees with {config_path}.")

    checkpoint: Dict[str, Any] = {
        "config": normalize_config(embedded if embedded is not None else sibling),
        "head_state_dict": {},
        "dino_trainable_state_dict": {},
        "quality_gate_state_dict": {},
    }
    prefixes = {
        "head.": "head_state_dict",
        "dino.": "dino_trainable_state_dict",
        "quality_gate.": "quality_gate_state_dict",
    }
    for key, value in load_file(str(checkpoint_path), device=str(map_location)).items():
        for prefix, state_key in prefixes.items():
            if key.startswith(prefix) and len(key) > len(prefix):
                checkpoint[state_key][key[len(prefix):]] = value
                break
        else:
            raise ValueError(f"Unexpected safetensors tensor key {key!r}.")
    if not checkpoint["head_state_dict"]:
        raise ValueError("Safetensors checkpoint contains no head tensors.")
    return checkpoint


def load_share_checkpoint(
    system: SHaReSystem,
    ckpt_or_path: str | Path | Dict[str, Any],
    strict: bool = True,
    map_location: str | torch.device = "cpu",
    base_dino_loaded: Optional[bool] = None,
) -> Dict[str, Any]:
    """Load a SHaRe checkpoint into `SHaReSystem` with strict key verification.

    Filters any non-persistent `mano.*` buffer keys (loaded separately from the user's local
    `MANO_LEFT.pkl` and `MANO_RIGHT.pkl`), then loads `head_state_dict`, optional
    `quality_gate_state_dict`, and DINOv3 backbone weights. Under `strict=True`, verifies that
    every active DINOv3 parameter is covered by either `dino_trainable_state_dict` or preloaded
    base DINOv3 weights (`--dino-ckpt`), and rejects shape-mismatched tensors.
    """
    ck = (
        ckpt_or_path
        if isinstance(ckpt_or_path, dict)
        else read_share_checkpoint(ckpt_or_path, map_location=map_location)
    )
    if "head_state_dict" not in ck:
        raise KeyError("Checkpoint missing required key 'head_state_dict'")

    clean_head_sd, ignored_mano = strip_mano_keys(ck["head_state_dict"])
    head_res = system.head.load_state_dict(clean_head_sd, strict=strict)

    qgate_loaded = False
    if ck.get("quality_gate_state_dict"):
        system.quality_gate.load_state_dict(ck["quality_gate_state_dict"], strict=strict)
        system.quality_gate.eval().requires_grad_(False)
        qgate_loaded = True

    dino_loaded_keys = 0
    dino_missing_keys: List[str] = []
    dino_unexpected_keys: List[str] = []
    dino_mismatched_keys: List[str] = []
    if system.dino is not None:
        d_sd = system.dino.state_dict()
        raw_dino_sd = ck.get("dino_trainable_state_dict") or {}
        compat: Dict[str, torch.Tensor] = {}
        for k, v in raw_dino_sd.items():
            if k not in d_sd:
                if not _is_optional_dino_key(k):
                    dino_unexpected_keys.append(k)
            elif d_sd[k].shape != v.shape:
                dino_mismatched_keys.append(f"{k}: ckpt={tuple(v.shape)} vs model={tuple(d_sd[k].shape)}")
            else:
                compat[k] = v.to(dtype=d_sd[k].dtype)

        if strict and dino_mismatched_keys:
            raise RuntimeError(
                "Shape mismatch while loading `dino_trainable_state_dict`: "
                + "; ".join(dino_mismatched_keys[:5])
            )
        if strict and dino_unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in `dino_trainable_state_dict` ({len(dino_unexpected_keys)}): "
                f"{dino_unexpected_keys[:5]}"
            )

        if compat:
            system.dino.load_state_dict(compat, strict=False)
            dino_loaded_keys = len(compat)

        has_base_vit = (
            bool(base_dino_loaded)
            if base_dino_loaded is not None
            else bool(getattr(system.dino, "_base_vit_loaded", False))
        )
        covered = set(compat.keys())
        if has_base_vit:
            covered.update(k for k in d_sd if k.startswith("vit."))

        dino_missing_keys = [
            k for k in d_sd if (k not in covered) and (not _is_optional_dino_key(k))
        ]
        if dino_missing_keys:
            msg = (
                f"SHaRe DINOv3 backbone has {len(dino_missing_keys)} uninitialized active parameters "
                f"(e.g. {dino_missing_keys[:5]}). Pass `--dino-ckpt /path/to/dinov3_vitl16.pth` "
                "for partial checkpoints or load a self-contained SHaRe checkpoint."
            )
            if strict:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    return {
        "config": normalize_config(ck.get("config")),
        "head_missing_keys": list(head_res.missing_keys),
        "head_unexpected_keys": list(head_res.unexpected_keys),
        "ignored_mano_buffers": len(ignored_mano),
        "quality_gate_loaded": qgate_loaded,
        "dino_loaded_keys": dino_loaded_keys,
        "dino_missing_active_keys": dino_missing_keys,
        "dino_unexpected_keys": dino_unexpected_keys,
        "dino_mismatched_keys": dino_mismatched_keys,
    }


def download_from_hf(
    repo_id: str = DEFAULT_HF_REPO,
    filename: str = DEFAULT_HF_FILENAME,
    local_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download a pretrained SHaRe checkpoint from Hugging Face Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Install `huggingface_hub` (`pip install huggingface_hub`) to download weights from "
            f"https://huggingface.co/{repo_id}"
        ) from exc

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=None if local_dir is None else str(local_dir),
        cache_dir=None if cache_dir is None else str(cache_dir),
        revision=revision,
    )
    return Path(local_path)
