"""Visual backbone (DINOv3-L multi-scale) and pluggable depth frontend registry for SHaRe.

Supported depth frontends:
  - `stereovit` (`stereovit_gray`): StereoViT stereo matcher (default for dense SHaRe).
  - `fast_foundationstereo` (`fast_fs`): NVIDIA Fast-FoundationStereo (auto micro-batched at `bs <= 4`).
  - `s2m2`: S2M2 XL (`CH384NTR3.pth`).
  - `depthpro2_mono` (`dp2_mono`): Apple DepthPro2-L strict single-camera metric depth (`vis_r=0`).
  - `precomputed`: `.npy`/`.npz` or per-frame directory disparity/depth loader with hole-preserving resize.
  - `none`: Disables dense depth (used by monocular fallback and the depth-free sparse-stereo variant).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import types
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from share.geometry import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_9ch_metric_geom,
    build_9ch_metric_geom_from_depth,
    depth_to_disparity,
    warp_depth_to_rectified,
)


def _cuda_amp_dtype(device: torch.device) -> torch.dtype:
    """Select BF16 on the target CUDA device if supported, otherwise FP16 (or FP32 on CPU)."""
    if device.type != "cuda":
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported"):
        try:
            with torch.cuda.device(device):
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
        except Exception:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
    return torch.float16


def _normalize_batched_cam(
    K_l: torch.Tensor,
    K_r: Optional[torch.Tensor],
    T_r2l: Optional[torch.Tensor],
    B: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Expand unbatched `(3, 3)` intrinsics or `(4, 4)` extrinsics to batch size `B`."""
    if K_l.ndim == 2:
        K_l = K_l.unsqueeze(0).expand(B, 3, 3)
    if K_r is not None and K_r.ndim == 2:
        K_r = K_r.unsqueeze(0).expand(B, 3, 3)
    if T_r2l is not None and T_r2l.ndim == 2:
        T_r2l = T_r2l.unsqueeze(0).expand(B, 4, 4)
    return K_l, K_r, T_r2l


def _normalize_precomputed_array(arr: np.ndarray, per_frame: bool) -> np.ndarray:
    """Normalize precomputed depth/disparity arrays to `(H, W)` (per-frame) or `(N, H, W)` (stacked)."""
    a = np.asarray(arr, dtype=np.float32)
    if per_frame:
        if a.ndim == 2:
            return a
        if a.ndim == 3 and a.shape[0] == 1:
            return a[0]
        if a.ndim == 4 and a.shape[:2] == (1, 1):
            return a[0, 0]
        raise ValueError(f"Expected per-frame 2D depth/disparity map, got shape {a.shape}")
    if a.ndim == 2:
        return a[None]
    if a.ndim == 3:
        return a
    if a.ndim == 4 and a.shape[1] == 1:
        return a[:, 0]
    raise ValueError(f"Expected precomputed depth/disparity shape (H, W), (N, H, W), or (N, 1, H, W), got {a.shape}")


def _resize_disparity_hole_safe(raw: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize disparity `(B, H0, W0)` to `(B, height, width)` scaling x-disparity without smearing holes."""
    scale_x = float(width) / max(float(raw.shape[-1]), 1.0)
    valid = torch.isfinite(raw) & (raw > 0.0)
    clean = torch.where(valid, raw, torch.zeros_like(raw))
    resized = F.interpolate(
        clean.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
    ).squeeze(1) * scale_x
    if bool(valid.all().item()):
        return resized
    coverage = F.interpolate(
        valid.float().unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
    ).squeeze(1)
    return torch.where(coverage >= 1.0 - 1e-6, resized, torch.zeros_like(resized))


def _load_dinov3_vitl16(dinov3_repo: Optional[str | Path] = None) -> nn.Module:
    """Instantiate Meta's `dinov3_vitl16` architecture (without downloading weights)."""
    try:
        from dinov3.hub.backbones import dinov3_vitl16

        return dinov3_vitl16(pretrained=False)
    except ImportError:
        pass

    if dinov3_repo is not None:
        return torch.hub.load(str(dinov3_repo), "dinov3_vitl16", source="local", pretrained=False)

    try:
        return torch.hub.load("facebookresearch/dinov3", "dinov3_vitl16", pretrained=False)
    except Exception as exc:
        raise ImportError(
            "Unable to import `dinov3_vitl16`. Install Meta DINOv3 "
            "(e.g. `pip install git+https://github.com/facebookresearch/dinov3.git`) "
            "or pass `dinov3_repo=/path/to/dinov3`."
        ) from exc


class SharedDINOv3DualView(nn.Module):
    """DINOv3 ViT-L/16 visual backbone with multi-layer (B12 + B18 + B24) token fusion."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        grid_size: Tuple[int, int] = (24, 32),
        use_multiscale: bool = True,
        device: torch.device | str = "cpu",
        dinov3_repo: Optional[str | Path] = None,
        vit_module: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.img_size = (grid_size[0] * 16, grid_size[1] * 16)
        self.use_multiscale = bool(use_multiscale)

        self.vit = vit_module if vit_module is not None else _load_dinov3_vitl16(dinov3_repo=dinov3_repo)
        self._base_vit_loaded = weights_path is not None
        if weights_path is not None:
            sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            self.vit.load_state_dict(sd, strict=True)
        self.vit.eval().requires_grad_(False)

        if self.use_multiscale:
            self.ms_norm12 = nn.LayerNorm(1024)
            self.ms_norm18 = nn.LayerNorm(1024)
            self.ms_fuse = nn.Sequential(
                nn.Linear(2048, 512),
                nn.GELU(),
                nn.Linear(512, 1024),
            )
            nn.init.zeros_(self.ms_fuse[-1].weight)
            nn.init.zeros_(self.ms_fuse[-1].bias)
        else:
            self.ms_norm12 = None
            self.ms_norm18 = None
            self.ms_fuse = None

        self.to(device)

    def _run_vit_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_multiscale:
            f12, f18, f24 = self.vit.get_intermediate_layers(x, n=(11, 17, 23), reshape=False, norm=True)
            shallow = torch.cat((self.ms_norm12(f12), self.ms_norm18(f18)), dim=-1)
            return f24 + self.ms_fuse(shallow)
        return self.vit.forward_features(x)["x_norm_patchtokens"]

    def _encode_single_batch(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)
        out = self._run_vit_tokens(x)
        B = x.shape[0]
        return out.reshape(B, self.grid_size[0], self.grid_size[1], 1024)

    @torch.no_grad()
    def extract_single(self, img_norm: torch.Tensor) -> torch.Tensor:
        """Single-view DINOv3-L forward returning `(B, grid_h, grid_w, 1024)`."""
        return self._encode_single_batch(img_norm)

    @torch.no_grad()
    def forward(
        self,
        left_norm: torch.Tensor,
        right_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if right_norm is None:
            return self._encode_single_batch(left_norm), None
        B = left_norm.shape[0]
        both = torch.cat((left_norm, right_norm), dim=0)
        feats = self._encode_single_batch(both)
        return feats[:B].contiguous(), feats[B:].contiguous()


# ---------------------------------------------------------------------------
# Pluggable Depth Frontend Registry
# ---------------------------------------------------------------------------

STEREO_FRONTEND_REGISTRY: Dict[str, Type["StereoDepthFrontend"]] = {}


def register_stereo_frontend(*names: str) -> Callable[[Type["StereoDepthFrontend"]], Type["StereoDepthFrontend"]]:
    """Register a `StereoDepthFrontend` implementation under one or more names."""

    def _decorator(cls: Type["StereoDepthFrontend"]) -> Type["StereoDepthFrontend"]:
        for name in names:
            STEREO_FRONTEND_REGISTRY[str(name).lower()] = cls
        return cls

    return _decorator


def list_stereo_frontends() -> List[str]:
    """Return sorted registered depth frontend names."""
    return sorted(STEREO_FRONTEND_REGISTRY.keys())


def build_stereo_frontend(name: str, **kwargs: Any) -> Optional["StereoDepthFrontend"]:
    """Instantiate a registered `StereoDepthFrontend` by name (or return `None` for `'none'`)."""
    key = str(name).strip().lower()
    if key in ("none", "mono", "disabled", ""):
        return None
    if key not in STEREO_FRONTEND_REGISTRY:
        raise ValueError(
            f"Unknown depth frontend {name!r}. Available frontends: {list_stereo_frontends()}"
        )
    return STEREO_FRONTEND_REGISTRY[key](**kwargs)


class StereoDepthFrontend(nn.Module, ABC):
    """Abstract interface for interchangeable stereo or monocular metric depth frontends."""

    frontend_name: str = "abstract"
    is_mono_depth: bool = False
    is_mono_only: bool = False

    def to(self, *args: Any, **kwargs: Any):
        """Move frontend submodules and keep `self.device` synchronized."""
        res = super().to(*args, **kwargs)
        dev = kwargs.get("device", None)
        if dev is None:
            for a in args:
                if isinstance(a, (torch.device, str, int)):
                    dev = a
                    break
        if dev is not None and hasattr(self, "device"):
            self.device = torch.device(dev)
        return res

    def _exec_device(self, fallback: torch.device) -> torch.device:
        """Resolve the live execution device from registered backend weights (or input fallback)."""
        for attr in ("_model", "_svit_model"):
            mod = getattr(self, attr, None)
            if isinstance(mod, nn.Module):
                p = next(mod.parameters(), None)
                if p is not None:
                    return p.device
                b = next(mod.buffers(), None)
                if b is not None:
                    return b.device
        if getattr(self, "_model_fn", None) is not None:
            return fallback
        return getattr(self, "device", fallback)

    @abstractmethod
    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Estimate positive left-view disparity `(B, H, W)` in pixels for `[0, 1]` RGB stereo pairs."""

    @torch.no_grad()
    def predict_metric_depth_or_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        K_l: torch.Tensor,
        K_r: torch.Tensor,
        T_r2l: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Return positive left-view disparity `(B, H, W)` in pixels."""
        del K_l, K_r, T_r2l, frame_indices
        return self.predict_disparity(left_01, right_01, frame_keys=frame_keys)

    @torch.no_grad()
    def forward(
        self,
        left_01: torch.Tensor,
        right_01: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        has_stereo: Optional[torch.Tensor] = None,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Run stereo matching on active stereo pairs and construct the 9-ch metric geometry tensor."""
        B, _C, H, W = left_01.shape
        device = left_01.device
        if right_01 is None or K_r is None or T_r2l is None:
            return {"geom9": None, "Z_map": None, "m_valid": None, "disp_px": None}
        K_l, K_r, T_r2l = _normalize_batched_cam(K_l, K_r, T_r2l, B)
        if has_stereo is None:
            has_stereo = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1) > 1e-4

        hs = has_stereo.to(device=device, dtype=torch.bool)
        if not hs.any():
            return {"geom9": None, "Z_map": None, "m_valid": None, "disp_px": None}

        if not hs.all():
            idx = torch.where(hs)[0]
            sub_keys = None if frame_keys is None else [frame_keys[int(i)] for i in idx.tolist()]
            sub_indices = None if frame_indices is None else [frame_indices[int(i)] for i in idx.tolist()]
            sub = self.forward(
                left_01[idx],
                right_01[idx],
                K_l[idx],
                K_r[idx],
                T_r2l[idx],
                has_stereo=torch.ones(len(idx), dtype=torch.bool, device=device),
                frame_keys=sub_keys,
                frame_indices=sub_indices,
            )
            out_full: Dict[str, Optional[torch.Tensor]] = {
                "geom9": None,
                "Z_map": None,
                "m_valid": None,
                "disp_px": None,
            }
            for k, v in sub.items():
                if v is not None:
                    buf = torch.zeros((B, *v.shape[1:]), device=device, dtype=v.dtype)
                    buf[idx] = v
                    out_full[k] = buf
            return out_full

        disp_px = self.predict_metric_depth_or_disparity(
            left_01,
            right_01,
            K_l,
            K_r,
            T_r2l,
            frame_keys=frame_keys,
            frame_indices=frame_indices,
        )
        if disp_px.ndim == 4 and disp_px.shape[1] == 1:
            disp_px = disp_px.squeeze(1)
        disp_px = disp_px.to(device=device, dtype=torch.float32)
        if disp_px.shape[-2:] != (H, W):
            disp_px = _resize_disparity_hole_safe(disp_px, H, W)
        disp_px = disp_px.contiguous()

        geom9, z_map, m_valid = build_9ch_metric_geom(left_01, right_01, disp_px, K_l, K_r, T_r2l, hs)
        return {"geom9": geom9, "Z_map": z_map, "m_valid": m_valid, "disp_px": disp_px}


@register_stereo_frontend("stereovit", "stereovit_gray")
class StereoViTGrayFrontend(StereoDepthFrontend):
    """Default StereoViT stereo frontend (`size=(448, 560)`)."""

    frontend_name = "stereovit"

    def __init__(
        self,
        checkpoint_dir: str | Path = "stereovit-l",
        stereo_size: Tuple[int, int] = (448, 560),
        stereo_gray: bool = True,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.checkpoint_dir = str(checkpoint_dir)
        self.stereo_size = (int(stereo_size[0]), int(stereo_size[1]))
        self.stereo_gray = bool(stereo_gray)
        self.device = torch.device(device)
        self._model_fn = model_fn
        self._stereovit = None
        self._svit_model = None

        if self._model_fn is None:
            try:
                import stereovit
            except ImportError as exc:
                raise ImportError(
                    "The `stereovit` package is required for backend='stereovit'. "
                    "Install StereoViT from its official repository or use --backend precomputed / none."
                ) from exc
            self._stereovit = stereovit
            use_dtype = dtype if (self.device.type == "cuda" and (dtype != torch.bfloat16 or _cuda_amp_dtype(self.device) == torch.bfloat16)) else (_cuda_amp_dtype(self.device) if self.device.type == "cuda" else torch.float32)
            self._svit_model = stereovit.load(self.checkpoint_dir, device=self.device, dtype=use_dtype)
            self._svit_model.eval().requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._svit_model is not None:
            self._svit_model.eval()
        return self

    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        del frame_keys
        if self._model_fn is not None:
            return self._model_fn(left_01, right_01).float().clone().detach().contiguous()
        exec_dev = self._exec_device(left_01.device)
        disp = self._stereovit.infer(
            self._svit_model,
            left_01.detach().to(exec_dev, dtype=torch.float32) * 255.0,
            right_01.detach().to(exec_dev, dtype=torch.float32) * 255.0,
            size=self.stereo_size,
            gray=self.stereo_gray,
        )
        return disp.to(device=left_01.device, dtype=torch.float32).clone().detach().contiguous()


@register_stereo_frontend("fast_foundationstereo", "fast_fs")
class FastFoundationStereoFrontend(StereoDepthFrontend):
    """Drop-in adapter for NVIDIA Fast-FoundationStereo (`NVlabs/Fast-FoundationStereo`).

    Micro-batches internally at `max_batch_size=4` to avoid cuDNN's 65,535 `grid_sample` limit at `384x512`.
    """

    frontend_name = "fast_foundationstereo"

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        repo_dir: Optional[str | Path] = None,
        scale: float = 1.0,
        valid_iters: int = 8,
        max_disp: int = 192,
        pad_multiple: int = 32,
        max_batch_size: int = 4,
        device: torch.device | str = "cuda",
        model_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.repo_dir = None if repo_dir is None else str(repo_dir)
        self.scale = float(scale)
        self.valid_iters = int(valid_iters)
        self.max_disp = int(max_disp)
        self.pad_multiple = int(pad_multiple)
        self.max_batch_size = int(max_batch_size)
        self.device = torch.device(device)
        self._model_fn = model_fn
        self._ffs_padder_cls = None
        self._model = None

        if self._model_fn is None:
            self._model = self._load_ffs_model()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._model is not None:
            self._model.eval()
        return self

    def _load_ffs_model(self) -> nn.Module:
        if self.repo_dir is not None:
            src_str = str(Path(self.repo_dir).resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        if self.checkpoint_path is None:
            raise ValueError(
                "FastFoundationStereoFrontend requires `checkpoint_path` "
                "(e.g. `model_best_bp2_serialize.pth`) or `model_fn`."
            )
        ckpt_p = Path(self.checkpoint_path)
        if not ckpt_p.is_file():
            raise FileNotFoundError(
                f"Fast-FoundationStereo checkpoint not found: {ckpt_p}\n"
                "Clone https://github.com/NVlabs/Fast-FoundationStereo and download its pretrained weights."
            )

        has_cc = bool(
            shutil.which(os.environ.get("CC", ""))
            or shutil.which("gcc")
            or shutil.which("cc")
            or shutil.which("clang")
        )
        try:
            if has_cc:
                import core.foundation_stereo  # noqa: F401
            else:
                orig_compile = torch.compile
                saved_triton = {
                    k: sys.modules[k] for k in list(sys.modules) if k == "triton" or k.startswith("triton.")
                }
                try:
                    torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
                    sys.modules["triton"] = None
                    import core.foundation_stereo  # noqa: F401
                finally:
                    torch.compile = orig_compile
                    sys.modules.pop("triton", None)
                    sys.modules.update(saved_triton)
            from core.utils.utils import InputPadder

            self._ffs_padder_cls = InputPadder
        except ImportError:
            self._ffs_padder_cls = None

        obj = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            if hasattr(obj, "args"):
                obj.args.valid_iters = int(self.valid_iters)
                obj.args.max_disp = int(self.max_disp)
            return obj.to(self.device).eval().requires_grad_(False)

        try:
            from core.foundation_stereo import FoundationStereo
            from omegaconf import OmegaConf
        except ImportError as exc:
            raise ImportError(
                "Unable to import `core.foundation_stereo.FoundationStereo` / `omegaconf`. "
                "Pass `repo_dir=/path/to/Fast-FoundationStereo` or use `--backend precomputed`."
            ) from exc

        cfg_path = ckpt_p.parent / "cfg.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Expected Fast-FoundationStereo config `cfg.yaml` alongside {ckpt_p}")
        cfg = OmegaConf.load(str(cfg_path))
        model = FoundationStereo(cfg)
        sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        model.load_state_dict(sd, strict=True)
        if hasattr(model, "args"):
            model.args.valid_iters = int(self.valid_iters)
            model.args.max_disp = int(self.max_disp)
        return model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def _predict_disparity_chunk(self, left_01: torch.Tensor, right_01: torch.Tensor) -> torch.Tensor:
        _B, _C, H, W = left_01.shape
        exec_dev = self._exec_device(left_01.device)
        l255 = (left_01.detach().to(exec_dev, dtype=torch.float32) * 255.0).contiguous()
        r255 = (right_01.detach().to(exec_dev, dtype=torch.float32) * 255.0).contiguous()

        if self.scale != 1.0:
            hs = max(self.pad_multiple, int(round(H * self.scale)))
            ws = max(self.pad_multiple, int(round(W * self.scale)))
            l_in = F.interpolate(l255, size=(hs, ws), mode="bilinear", align_corners=False)
            r_in = F.interpolate(r255, size=(hs, ws), mode="bilinear", align_corners=False)
        else:
            l_in, r_in = l255, r255

        h_run, w_run = l_in.shape[-2:]
        padder = None
        if self._ffs_padder_cls is not None:
            padder = self._ffs_padder_cls(l_in.shape, divis_by=self.pad_multiple, force_square=False)
            l_pad, r_pad = padder.pad(l_in, r_in)
        else:
            m = max(1, self.pad_multiple)
            ph = (-h_run) % m
            pw = (-w_run) % m
            if ph or pw:
                l_pad = F.pad(l_in, (0, pw, 0, ph), mode="replicate")
                r_pad = F.pad(r_in, (0, pw, 0, ph), mode="replicate")
            else:
                l_pad, r_pad = l_in, r_in

        if self._model_fn is not None:
            disp = self._model_fn(l_pad, r_pad)
        else:
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", enabled=(exec_dev.type == "cuda"), dtype=torch.float16),
            ):
                try:
                    disp = self._model.forward(
                        l_pad, r_pad, iters=self.valid_iters, test_mode=True, optimize_build_volume="pytorch1"
                    )
                except TypeError:
                    disp = self._model.forward(l_pad, r_pad, iters=self.valid_iters, test_mode=True)
                if isinstance(disp, (tuple, list)):
                    disp = disp[-1]

        disp = disp.float()
        if padder is not None:
            disp = padder.unpad(disp)
            if disp.ndim == 4:
                disp = disp.squeeze(1)
        else:
            if disp.ndim == 4:
                disp = disp[:, 0]
            disp = disp[:, :h_run, :w_run]

        if (h_run, w_run) != (H, W):
            disp = _resize_disparity_hole_safe(disp, H, W)
        return disp.clamp_min(0.0).to(device=left_01.device, dtype=torch.float32).clone().detach().contiguous()

    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        del frame_keys
        B = left_01.shape[0]
        if self.max_batch_size > 0 and B > self.max_batch_size:
            chunks = [
                self._predict_disparity_chunk(
                    left_01[s : s + self.max_batch_size],
                    right_01[s : s + self.max_batch_size],
                )
                for s in range(0, B, self.max_batch_size)
            ]
            return torch.cat(chunks, dim=0).contiguous()
        return self._predict_disparity_chunk(left_01, right_01)


@register_stereo_frontend("s2m2")
class S2M2Frontend(StereoDepthFrontend):
    """Drop-in adapter for S2M2 XL stereo matching (`CH384NTR3.pth`)."""

    frontend_name = "s2m2"

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        repo_dir: Optional[str | Path] = None,
        feature_channels: int = 384,
        num_transformer: int = 3,
        refine_iter: int = 3,
        pad_multiple: int = 32,
        input_range: str = "255",
        device: torch.device | str = "cuda",
        model_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.repo_dir = None if repo_dir is None else str(repo_dir)
        self.feature_channels = int(feature_channels)
        self.num_transformer = int(num_transformer)
        self.refine_iter = int(refine_iter)
        self.pad_multiple = int(pad_multiple)
        self.input_range = str(input_range)
        self.device = torch.device(device)
        self._model_fn = model_fn
        self._s2m2_pad = None
        self._s2m2_crop = None
        self._model = None

        if self._model_fn is None:
            self._model = self._load_s2m2_model()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._model is not None:
            self._model.eval()
        return self

    def _load_s2m2_model(self) -> nn.Module:
        if self.repo_dir is not None:
            src_str = str(Path(self.repo_dir).resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        if self.checkpoint_path is None:
            raise ValueError("S2M2Frontend requires `checkpoint_path` (e.g. `CH384NTR3.pth`) or `model_fn`.")
        ckpt_p = Path(self.checkpoint_path)
        if not ckpt_p.is_file():
            raise FileNotFoundError(
                f"S2M2 checkpoint not found: {ckpt_p}\n"
                "Provide a valid S2M2 checkpoint path and `repo_dir=/path/to/S2M2/src`, "
                "or use `--backend precomputed`."
            )

        try:
            from s2m2.core.model.s2m2 import S2M2
            from s2m2.core.utils.image_utils import image_crop, image_pad

            self._s2m2_pad = image_pad
            self._s2m2_crop = image_crop
            model = S2M2(
                feature_channels=self.feature_channels,
                dim_expansion=1,
                num_transformer=self.num_transformer,
                use_positivity=True,
                refine_iter=self.refine_iter,
            )
            ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
            sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            res = model.load_state_dict(sd, strict=False)
            if res.missing_keys:
                raise RuntimeError(f"S2M2 missing checkpoint keys: {res.missing_keys[:8]}")
            return model.to(self.device).eval().requires_grad_(False)
        except ImportError:
            pass

        try:
            jit_m = torch.jit.load(str(ckpt_p), map_location=self.device)
            return jit_m.eval()
        except Exception:
            pass

        obj = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            return obj.to(self.device).eval().requires_grad_(False)

        raise ImportError(
            "Unable to import `s2m2.core.model.s2m2.S2M2`. Pass `repo_dir=/path/to/S2M2/src`, "
            "a TorchScript checkpoint, `model_fn`, or use `--backend precomputed`."
        )

    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        del frame_keys
        _B, _C, H, W = left_01.shape
        exec_dev = self._exec_device(left_01.device)
        scale_val = 255.0 if self.input_range == "255" else 1.0
        l_in = (left_01.detach().to(exec_dev, dtype=torch.float32) * scale_val).contiguous()
        r_in = (right_01.detach().to(exec_dev, dtype=torch.float32) * scale_val).contiguous()

        m = max(1, self.pad_multiple)
        if self._s2m2_pad is not None:
            l_pad = self._s2m2_pad(l_in, m)
            r_pad = self._s2m2_pad(r_in, m)
        else:
            ph = (-H) % m
            pw = (-W) % m
            if ph or pw:
                l_pad = F.pad(l_in, (0, pw, 0, ph), mode="replicate")
                r_pad = F.pad(r_in, (0, pw, 0, ph), mode="replicate")
            else:
                l_pad, r_pad = l_in, r_in

        if self._model_fn is not None:
            disp = self._model_fn(l_pad, r_pad)
        else:
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", enabled=(exec_dev.type == "cuda"), dtype=torch.float16),
            ):
                out = self._model(l_pad, r_pad)
                if isinstance(out, dict):
                    disp = out.get("disp", out.get("disparity", next(iter(out.values()))))
                elif isinstance(out, (tuple, list)):
                    disp = out[0]
                else:
                    disp = out

        disp = disp.float()
        if self._s2m2_crop is not None:
            disp = self._s2m2_crop(disp, (H, W))
            if disp.ndim == 4:
                disp = disp.squeeze(1)
        else:
            if disp.ndim == 4:
                disp = disp[:, 0]
            disp = disp[:, :H, :W]
        return disp.clamp_min(0.0).to(device=left_01.device, dtype=torch.float32).clone().detach().contiguous()


@register_stereo_frontend("depthpro2_mono", "dp2_mono")
class DepthPro2MonoFrontend(StereoDepthFrontend):
    """Strict single-camera Apple DepthPro2-L metric depth frontend (`vis_r=0`, zero right-eye inputs)."""

    frontend_name = "depthpro2_mono"
    is_mono_depth: bool = True
    is_mono_only: bool = True

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        repo_dir: Optional[str | Path] = None,
        c_warp_val: float = 0.15,
        backbone_preset: str = "vit_large_patch16_dinov3.lvd1689m",
        device: torch.device | str = "cuda",
        model_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        **_ignored: Any,
    ):
        super().__init__()
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.repo_dir = None if repo_dir is None else str(repo_dir)
        self.c_warp_val = float(c_warp_val)
        self.backbone_preset = str(backbone_preset)
        self.device = torch.device(device)
        self._model_fn = model_fn
        self._model: Optional[nn.Module] = None
        self.register_buffer(
            "im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        if self._model_fn is None:
            self._model = self._load_dp2_model()
            self.to(self.device)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._model is not None:
            self._model.eval()
        return self

    def _load_dp2_model(self) -> nn.Module:
        if self.repo_dir is not None:
            src_str = str(Path(self.repo_dir).resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        if self.checkpoint_path is None:
            raise ValueError(
                "DepthPro2MonoFrontend requires `checkpoint_path` (e.g. `depthpro2-l.pt`) or `model_fn`."
            )
        ckpt_p = Path(self.checkpoint_path)
        if not ckpt_p.is_file():
            raise FileNotFoundError(
                f"DepthPro2 checkpoint not found: {ckpt_p}\n"
                "Install Apple Depth Pro 2 and pass `--dp2-repo /path/to/ml-depth-pro-2/src --dp2-ckpt /path/to/depthpro2-l.pt`."
            )

        if "pillow_heif" not in sys.modules and importlib.util.find_spec("pillow_heif") is None:
            sys.modules["pillow_heif"] = types.SimpleNamespace(register_heif_opener=lambda: None)

        try:
            from depth_pro_2 import DepthPro2Config, create_model_and_transforms
        except ImportError as exc:
            raise ImportError(
                "Unable to import `depth_pro_2`. Pass `repo_dir=/path/to/ml-depth-pro-2/src` "
                "or provide a custom `model_fn(left_01, K_l) -> depth_m`."
            ) from exc

        cfg_dp2 = DepthPro2Config(
            backbone_preset=self.backbone_preset,
            reassembled_blocks=(5, 11, 17, 23),
            cross_frame_blocks=(9, 11, 13, 15, 17, 19, 21, 23),
            dims_reassemble=(256, 512, 1024, 1024),
            dim_decoder=256,
            repo_id=None,
            subfolder=None,
            checkpoint_uri=str(ckpt_p),
            fov_checkpoint_uri=None,
        )
        prec = _cuda_amp_dtype(self.device)
        model, _ = create_model_and_transforms(cfg_dp2, device=self.device, precision=prec)
        return model.eval().requires_grad_(False)

    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "DepthPro2MonoFrontend predicts single-camera metric depth directly; "
            "call `forward(left_01, None, K_l, None, None)` or `predict_metric_depth(left_01, K_l)`."
        )

    @torch.no_grad()
    def predict_metric_depth(self, left_01: torch.Tensor, K_l: torch.Tensor) -> torch.Tensor:
        """Predict single-frame metric depth `(B, 1, H, W)` in metres from `left_01` and `K_l`."""
        B = left_01.shape[0]
        K_l, _, _ = _normalize_batched_cam(K_l, None, None, B)
        if self._model_fn is not None:
            z = self._model_fn(left_01, K_l).float()
            if z.ndim == 3:
                z = z.unsqueeze(1)
            return z.to(device=left_01.device, dtype=torch.float32).clone().detach().contiguous()

        exec_dev = self._exec_device(left_01.device)
        x_dev = left_01.detach().to(device=exec_dev, dtype=torch.float32)
        x_norm = (x_dev - self.im_mean.to(exec_dev)) / self.im_std.to(exec_dev)
        depths = []
        with torch.inference_mode():
            for i in range(B):
                fx_i = float(K_l[i, 0, 0].detach().float().item())
                pred = self._model.infer(x_norm[i], f_px=fx_i)
                d_i = pred["depth"]
                if d_i is None:
                    raise RuntimeError("DepthPro2.infer returned depth=None despite explicit f_px")
                depths.append(d_i.float())
        return torch.stack(depths, dim=0).unsqueeze(1).to(device=left_01.device, dtype=torch.float32).clone().detach().contiguous()

    @torch.no_grad()
    def forward(
        self,
        left_01: torch.Tensor,
        right_01: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        has_stereo: Optional[torch.Tensor] = None,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Run strictly on `left_01` and `K_l` (ignores right-camera inputs)."""
        del right_01, K_r, T_r2l, has_stereo, frame_keys, frame_indices
        B = left_01.shape[0]
        device = left_01.device
        K_l, _, _ = _normalize_batched_cam(K_l, None, None, B)
        hd = torch.ones(B, dtype=torch.bool, device=device)
        z_m = self.predict_metric_depth(left_01, K_l)
        g9, z_out, mv = build_9ch_metric_geom_from_depth(
            left_01,
            z_m,
            K_l,
            has_depth=hd,
            c_warp_val=self.c_warp_val,
        )
        return {"geom9": g9, "Z_map": z_out, "m_valid": mv, "disp_px": None}


@register_stereo_frontend("precomputed")
class PrecomputedStereoFrontend(StereoDepthFrontend):
    """Loads precomputed disparity (px) or metric depth (m) from `.npy`/`.npz` files or arrays.

    By default (`in_unrectified_frame=False`), maps are assumed aligned with the camera geometry
    entering SHaRe (rectified left view when `--rectify-stereo` is active). Set
    `in_unrectified_frame=True` with metric depth maps to automatically reproject original-camera
    depth into the rectified left camera via `warp_depth_to_rectified`.
    """

    frontend_name = "precomputed"

    def __init__(
        self,
        source_path: Optional[str | Path] = None,
        array: Optional[np.ndarray | torch.Tensor] = None,
        value_kind: str = "auto",
        mono_depth: bool = False,
        in_unrectified_frame: bool = False,
        c_warp_val: float = 0.15,
        device: torch.device | str = "cpu",
        **_ignored: Any,
    ):
        super().__init__()
        if source_path is None and array is None:
            raise ValueError("PrecomputedStereoFrontend requires either `source_path` or `array`.")
        self.source_path = None if source_path is None else Path(source_path)
        self.value_kind = str(value_kind).lower()
        if self.value_kind not in ("auto", "disparity", "depth"):
            raise ValueError(f"Unsupported value_kind={value_kind!r}; expected 'auto', 'disparity', or 'depth'.")
        self.is_mono_depth = bool(mono_depth)
        self.is_mono_only = bool(mono_depth)
        self.in_unrectified_frame = bool(in_unrectified_frame)
        self.c_warp_val = float(c_warp_val)
        self.device = torch.device(device)
        self._cursor = 0
        self._stacked: Optional[np.ndarray] = None
        self._rect_ctx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Optional[np.ndarray], int]] = None
        default_kind = "depth" if self.is_mono_depth else "disparity"
        self._resolved_kind: str = default_kind if self.value_kind == "auto" else self.value_kind

        if array is not None:
            arr = array.detach().cpu().numpy() if isinstance(array, torch.Tensor) else np.asarray(array)
            self._stacked = _normalize_precomputed_array(arr, per_frame=False)
        elif self.source_path is not None and self.source_path.is_file():
            self._stacked, inferred = self._load_single_file(
                self.source_path, value_kind=self.value_kind, mono_depth=self.is_mono_depth, per_frame=False
            )
            if self.value_kind == "auto":
                self._resolved_kind = inferred
        elif self.source_path is not None and not self.source_path.is_dir():
            raise FileNotFoundError(f"Precomputed depth/disparity source not found: {self.source_path}")

        if self.is_mono_depth and self._stacked is not None and self._resolved_kind != "depth":
            raise ValueError(
                f"PrecomputedStereoFrontend(mono_depth=True) requires metric depth maps, "
                f"but resolved kind={self._resolved_kind!r} from {self.source_path or 'array'}."
            )

    def reset_cursor(self, index: int = 0) -> None:
        """Reset sequential frame cursor when starting a new clip."""
        self._cursor = int(index)

    def set_rectification_context(
        self,
        K_orig: Optional[np.ndarray],
        R_rect_L: Optional[np.ndarray],
        K_rect: Optional[np.ndarray],
        orig_hw: Optional[Tuple[int, int]] = None,
        was_rectified: Optional[np.ndarray] = None,
        index_offset: int = 0,
    ) -> None:
        """Attach (or clear with `None`) per-frame rectification geometry for unrectified metric depth."""
        if K_orig is None or R_rect_L is None or K_rect is None:
            self._rect_ctx = None
        else:
            self._rect_ctx = (
                np.asarray(K_orig, dtype=np.float64),
                np.asarray(R_rect_L, dtype=np.float64),
                np.asarray(K_rect, dtype=np.float64),
                (int(orig_hw[0]), int(orig_hw[1])) if orig_hw is not None else (-1, -1),
                None if was_rectified is None else np.asarray(was_rectified, dtype=bool),
                int(index_offset),
            )

    @staticmethod
    def _load_single_file(
        path: Path,
        value_kind: str = "auto",
        mono_depth: bool = False,
        per_frame: bool = False,
    ) -> Tuple[np.ndarray, str]:
        disp_keys = ("disp_px", "disp", "disparity")
        depth_keys = ("depth_m", "depth", "Z_map", "z_map", "Z")
        vk = str(value_kind).lower()

        if path.suffix.lower() == ".npy":
            arr = _normalize_precomputed_array(np.load(str(path)), per_frame=per_frame)
            kind = ("depth" if mono_depth else "disparity") if vk == "auto" else vk
            return arr, kind

        if path.suffix.lower() == ".npz":
            with np.load(str(path)) as z:
                if vk == "depth":
                    for k in depth_keys:
                        if k in z:
                            return _normalize_precomputed_array(z[k], per_frame=per_frame), "depth"
                    if len(z.files) == 1 and z.files[0] not in disp_keys:
                        return _normalize_precomputed_array(z[z.files[0]], per_frame=per_frame), "depth"
                    raise KeyError(
                        f"Requested value_kind='depth' but {path} contains keys {z.files} "
                        f"(expected one of {depth_keys})."
                    )
                if vk == "disparity":
                    for k in disp_keys:
                        if k in z:
                            return _normalize_precomputed_array(z[k], per_frame=per_frame), "disparity"
                    if len(z.files) == 1 and z.files[0] not in depth_keys:
                        return _normalize_precomputed_array(z[z.files[0]], per_frame=per_frame), "disparity"
                    raise KeyError(
                        f"Requested value_kind='disparity' but {path} contains keys {z.files} "
                        f"(expected one of {disp_keys})."
                    )
                # value_kind == "auto"
                if mono_depth:
                    for k in depth_keys:
                        if k in z:
                            return _normalize_precomputed_array(z[k], per_frame=per_frame), "depth"
                for k in disp_keys:
                    if k in z:
                        return _normalize_precomputed_array(z[k], per_frame=per_frame), "disparity"
                for k in depth_keys:
                    if k in z:
                        return _normalize_precomputed_array(z[k], per_frame=per_frame), "depth"
                first_key = next(iter(z.files))
                arr = _normalize_precomputed_array(z[first_key], per_frame=per_frame)
                kind = "depth" if ("depth" in first_key.lower() or first_key.lower().startswith("z")) else "disparity"
                return arr, kind
        raise ValueError(f"Unsupported precomputed file format: {path}")

    def _resolve_dir_frame(self, idx: int, key: Optional[str]) -> Tuple[np.ndarray, str]:
        assert self.source_path is not None
        candidates: List[Path] = []
        if key is not None:
            candidates.extend([self.source_path / f"{key}.npy", self.source_path / f"{key}.npz", self.source_path / key])
        candidates.extend(
            [
                self.source_path / f"{idx:06d}.npy",
                self.source_path / f"{idx:06d}.npz",
                self.source_path / f"frame_{idx:06d}.npy",
                self.source_path / f"frame_{idx:06d}.npz",
                self.source_path / f"{idx}.npy",
                self.source_path / f"{idx}.npz",
            ]
        )
        for p in candidates:
            if p.is_file():
                return self._load_single_file(
                    p, value_kind=self.value_kind, mono_depth=self.is_mono_depth, per_frame=True
                )
        raise FileNotFoundError(
            f"No precomputed disparity/depth file found for frame idx={idx}, key={key!r} under {self.source_path}"
        )

    def _fetch_batch(
        self,
        B: int,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, str, List[int]]:
        if frame_indices is not None:
            indices = [int(i) for i in frame_indices]
            if len(indices) != B:
                raise ValueError(f"frame_indices length ({len(indices)}) does not match batch size ({B})")
        else:
            indices = list(range(self._cursor, self._cursor + B))
            self._cursor += B

        if self._stacked is not None:
            n_avail = len(self._stacked)
            for idx in indices:
                if idx < 0 or idx >= n_avail:
                    raise IndexError(
                        f"Precomputed array index {idx} out of range for length {n_avail}. "
                        "Call `reset_cursor(0)` when starting a new clip."
                    )
            if frame_indices is not None and indices:
                self._cursor = max(self._cursor, max(indices) + 1)
            batch_np = self._stacked[indices].copy()
            return torch.from_numpy(batch_np).float(), self._resolved_kind, indices

        frames: List[np.ndarray] = []
        kinds: List[str] = []
        for i, fi in enumerate(indices):
            fk = None if frame_keys is None else frame_keys[i]
            arr, kind = self._resolve_dir_frame(fi, fk)
            frames.append(arr)
            kinds.append(kind)
        if len(set(kinds)) > 1:
            raise ValueError(
                f"Mixed precomputed map kinds within a single batch ({kinds}); "
                "pass explicit --precomputed-kind or keep per-frame directory units consistent."
            )
        if frame_indices is not None and indices:
            self._cursor = max(self._cursor, max(indices) + 1)
        shapes = {f.shape for f in frames}
        if len(shapes) > 1:
            raise ValueError(f"Inconsistent precomputed map spatial shapes within a batch: {sorted(shapes)}")
        return torch.from_numpy(np.stack(frames, axis=0)).float(), (kinds[0] if kinds else self._resolved_kind), indices

    def _reproject_depth_if_needed(
        self, raw: torch.Tensor, indices: Sequence[int], H: int, W: int
    ) -> torch.Tensor:
        if self._rect_ctx is None or not self.in_unrectified_frame:
            if raw.shape[-2:] != (H, W):
                raw = F.interpolate(raw.unsqueeze(1), size=(H, W), mode="nearest").squeeze(1)
            return raw
        K_orig, R_rect_L, K_rect, orig_hw, was_rect, index_offset = self._rect_ctx
        raw_np = raw.detach().cpu().numpy()
        warped = []
        for i, fi in enumerate(indices):
            local_i = int(fi) - index_offset
            if was_rect is not None and not bool(was_rect[local_i]):
                r_i = raw[i : i + 1]
                if r_i.shape[-2:] != (H, W):
                    r_i = F.interpolate(r_i.unsqueeze(1), size=(H, W), mode="nearest").squeeze(1)
                warped.append(r_i[0].detach().cpu().numpy().astype(np.float32))
                continue
            Ko = K_orig[local_i].copy()
            dh, dw = raw_np[i].shape[:2]
            if orig_hw[0] > 0 and (dh, dw) != orig_hw:
                Ko[0, :] *= float(dw) / float(orig_hw[1])
                Ko[1, :] *= float(dh) / float(orig_hw[0])
            warped.append(warp_depth_to_rectified(raw_np[i], Ko, R_rect_L[local_i], K_rect[local_i], (H, W)))
        return torch.from_numpy(np.stack(warped, axis=0)).to(device=raw.device, dtype=torch.float32)

    @torch.no_grad()
    def predict_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        del right_01
        B, _C, H, W = left_01.shape
        raw, kind, _indices = self._fetch_batch(B, frame_keys=frame_keys, frame_indices=frame_indices)
        if kind != "disparity":
            raise RuntimeError(
                "Precomputed source holds metric depth maps; call `forward(...)` or "
                "`predict_metric_depth_or_disparity(...)` with camera intrinsics and extrinsics."
            )
        if self._rect_ctx is not None and self.in_unrectified_frame:
            raise ValueError(
                "Cannot reproject unrectified disparity maps into a rectified stereo camera; "
                "provide metric depth (`--precomputed-kind depth --precomputed-in-orig-frame`) "
                "or disparity maps computed on the rectified stereo images."
            )
        raw = raw.to(device=left_01.device, dtype=torch.float32)
        if raw.ndim == 4 and raw.shape[1] == 1:
            raw = raw.squeeze(1)
        if raw.shape[-2:] != (H, W):
            raw = _resize_disparity_hole_safe(raw, H, W)
        return raw.contiguous()

    @torch.no_grad()
    def predict_metric_depth_or_disparity(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        K_l: torch.Tensor,
        K_r: torch.Tensor,
        T_r2l: torch.Tensor,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        del right_01
        B, _C, H, W = left_01.shape
        raw, kind, indices = self._fetch_batch(B, frame_keys=frame_keys, frame_indices=frame_indices)
        raw = raw.to(device=left_01.device, dtype=torch.float32)
        if raw.ndim == 4 and raw.shape[1] == 1:
            raw = raw.squeeze(1)
        if kind == "depth":
            raw = self._reproject_depth_if_needed(raw, indices, H, W)
            return depth_to_disparity(raw, K_l, K_r, T_r2l).contiguous()

        if self._rect_ctx is not None and self.in_unrectified_frame:
            raise ValueError(
                "Cannot reproject unrectified disparity maps into a rectified stereo camera; "
                "provide metric depth (`--precomputed-kind depth --precomputed-in-orig-frame`) "
                "or disparity maps computed on the rectified stereo images."
            )
        if raw.shape[-2:] != (H, W):
            raw = _resize_disparity_hole_safe(raw, H, W)
        return raw.contiguous()

    @torch.no_grad()
    def forward(
        self,
        left_01: torch.Tensor,
        right_01: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        has_stereo: Optional[torch.Tensor] = None,
        frame_keys: Optional[Sequence[str]] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        B, _C, H, W = left_01.shape
        if self.is_mono_depth:
            K_l, _, _ = _normalize_batched_cam(K_l, None, None, B)
            raw, kind, indices = self._fetch_batch(B, frame_keys=frame_keys, frame_indices=frame_indices)
            if kind != "depth":
                raise ValueError(
                    "PrecomputedStereoFrontend(mono_depth=True) requires metric depth maps "
                    "(pass `--precomputed-kind depth`)."
                )
            raw = raw.to(device=left_01.device, dtype=torch.float32)
            if raw.ndim == 4 and raw.shape[1] == 1:
                raw = raw.squeeze(1)
            raw = self._reproject_depth_if_needed(raw, indices, H, W)
            hd = torch.ones(B, dtype=torch.bool, device=left_01.device)
            g9, z_out, mv = build_9ch_metric_geom_from_depth(
                left_01, raw, K_l, has_depth=hd, c_warp_val=self.c_warp_val
            )
            return {"geom9": g9, "Z_map": z_out, "m_valid": mv, "disp_px": None}

        # Preserve exact clip-timeline alignment even when `has_stereo` skips frames in a batch.
        if frame_indices is None:
            frame_indices = list(range(self._cursor, self._cursor + B))
            self._cursor += B
        if right_01 is None or K_r is None or T_r2l is None:
            return {"geom9": None, "Z_map": None, "m_valid": None, "disp_px": None}
        K_l, K_r, T_r2l = _normalize_batched_cam(K_l, K_r, T_r2l, B)
        hs = (
            (torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1) > 1e-4)
            if has_stereo is None
            else has_stereo.to(device=left_01.device, dtype=torch.bool)
        )
        if not hs.any():
            return {"geom9": None, "Z_map": None, "m_valid": None, "disp_px": None}

        idx = torch.where(hs)[0]
        sub_keys = None if frame_keys is None else [frame_keys[int(i)] for i in idx.tolist()]
        sub_indices = [int(frame_indices[int(i)]) for i in idx.tolist()]
        raw, kind, resolved_indices = self._fetch_batch(len(idx), frame_keys=sub_keys, frame_indices=sub_indices)
        raw = raw.to(device=left_01.device, dtype=torch.float32)
        if raw.ndim == 4 and raw.shape[1] == 1:
            raw = raw.squeeze(1)

        if kind == "depth":
            raw = self._reproject_depth_if_needed(raw, resolved_indices, H, W)
            disp_valid = torch.isfinite(raw) & (raw >= 0.08) & (raw <= 4.0)
            disp_sub = depth_to_disparity(raw, K_l[idx], K_r[idx], T_r2l[idx]).contiguous()
        else:
            if self._rect_ctx is not None and self.in_unrectified_frame:
                raise ValueError(
                    "Cannot reproject unrectified disparity maps into a rectified stereo camera; "
                    "provide metric depth (`--precomputed-kind depth --precomputed-in-orig-frame`) "
                    "or disparity maps computed on the rectified stereo images."
                )
            if raw.shape[-2:] != (H, W):
                raw = _resize_disparity_hole_safe(raw, H, W)
            disp_sub = raw.contiguous()
            disp_valid = None

        g9_sub, z_sub, mv_sub = build_9ch_metric_geom(
            left_01[idx],
            right_01[idx],
            disp_sub,
            K_l[idx],
            K_r[idx],
            T_r2l[idx],
            torch.ones(len(idx), dtype=torch.bool, device=left_01.device),
            disp_valid=disp_valid,
        )
        if hs.all():
            return {"geom9": g9_sub, "Z_map": z_sub, "m_valid": mv_sub, "disp_px": disp_sub}

        out_full: Dict[str, Optional[torch.Tensor]] = {}
        for k, v in (("geom9", g9_sub), ("Z_map", z_sub), ("m_valid", mv_sub), ("disp_px", disp_sub)):
            buf = torch.zeros((B, *v.shape[1:]), device=left_01.device, dtype=v.dtype)
            buf[idx] = v
            out_full[k] = buf
        return out_full


def add_depth_frontend_args(parser: argparse.ArgumentParser, default_backend: Optional[str] = None) -> None:
    """Register consistent CLI flags for all pluggable depth frontends."""
    parser.add_argument(
        "--backend",
        type=str,
        default=default_backend,
        choices=["none", *list_stereo_frontends()],
        help=(
            "Depth frontend (`none` for monocular fallback or sparse-stereo checkpoints). "
            "When omitted, resolves from `--config` or the checkpoint config."
        ),
    )
    parser.add_argument("--stereovit-dir", type=Path, default=Path("stereovit-l"), help="StereoViT checkpoint directory")
    parser.add_argument("--no-stereo-gray", action="store_true", help="Disable luminance input conversion for StereoViT")
    parser.add_argument("--ffs-repo", type=Path, default=None, help="Path to Fast-FoundationStereo repository")
    parser.add_argument("--ffs-ckpt", type=Path, default=None, help="Path to Fast-FoundationStereo checkpoint")
    parser.add_argument("--ffs-scale", type=float, default=1.0, help="Fast-FoundationStereo input scale")
    parser.add_argument("--ffs-iters", type=int, default=8, help="Fast-FoundationStereo refinement iterations")
    parser.add_argument("--ffs-max-disp", type=int, default=192, help="Fast-FoundationStereo max disparity")
    parser.add_argument("--ffs-max-batch-size", type=int, default=4, help="Fast-FoundationStereo micro-batch cap")
    parser.add_argument("--s2m2-repo", type=Path, default=None, help="Path to S2M2 `src` directory")
    parser.add_argument("--s2m2-ckpt", type=Path, default=None, help="Path to S2M2 XL checkpoint (e.g. CH384NTR3.pth)")
    parser.add_argument("--s2m2-feature-channels", type=int, default=384)
    parser.add_argument("--s2m2-num-transformer", type=int, default=3)
    parser.add_argument("--s2m2-refine-iter", type=int, default=3)
    parser.add_argument("--s2m2-input-range", type=str, default="255", choices=["01", "255"])
    parser.add_argument("--dp2-repo", type=Path, default=None, help="Path to Depth Pro 2 `src` directory")
    parser.add_argument("--dp2-ckpt", type=Path, default=None, help="Path to Depth Pro 2-L checkpoint (.pt)")
    parser.add_argument("--dp2-c-warp", type=float, default=0.15, help="Neutral warp proxy for monocular depth")
    parser.add_argument("--precomputed-path", type=Path, default=None, help="Precomputed disparity/depth file or directory")
    parser.add_argument(
        "--precomputed-kind",
        type=str,
        default="auto",
        choices=["auto", "disparity", "depth"],
        help="Units of precomputed maps (`auto` defaults `.npy` to disparity; pass `depth` for metric `.npy`)",
    )
    parser.add_argument("--precomputed-mono-depth", action="store_true", help="Treat precomputed depth as strict mono (vis_r=0)")
    parser.add_argument(
        "--precomputed-in-orig-frame",
        action="store_true",
        help="Reproject unrectified original-left-camera metric depth into the rectified camera when --rectify-stereo is active",
    )


def build_frontend_kwargs_from_args(args: argparse.Namespace, backend: Optional[str] = None) -> Dict[str, Any]:
    """Translate parsed CLI arguments into keyword arguments for `build_stereo_frontend`."""
    raw = backend if backend is not None else getattr(args, "backend", None)
    if raw is None:
        return {}
    name = str(raw).strip().lower()
    if name in ("none", "mono", "disabled", ""):
        return {}
    if name in ("stereovit", "stereovit_gray"):
        kw: Dict[str, Any] = {
            "checkpoint_dir": args.stereovit_dir,
            "device": args.device,
        }
        if bool(getattr(args, "no_stereo_gray", False)):
            kw["stereo_gray"] = False
        return kw
    if name in ("fast_foundationstereo", "fast_fs"):
        return {
            "repo_dir": args.ffs_repo,
            "checkpoint_path": args.ffs_ckpt,
            "scale": args.ffs_scale,
            "valid_iters": args.ffs_iters,
            "max_disp": args.ffs_max_disp,
            "max_batch_size": args.ffs_max_batch_size,
            "device": args.device,
        }
    if name == "s2m2":
        return {
            "repo_dir": args.s2m2_repo,
            "checkpoint_path": args.s2m2_ckpt,
            "feature_channels": args.s2m2_feature_channels,
            "num_transformer": args.s2m2_num_transformer,
            "refine_iter": args.s2m2_refine_iter,
            "input_range": args.s2m2_input_range,
            "device": args.device,
        }
    if name in ("depthpro2_mono", "dp2_mono"):
        return {
            "repo_dir": args.dp2_repo,
            "checkpoint_path": args.dp2_ckpt,
            "c_warp_val": args.dp2_c_warp,
            "device": args.device,
        }
    if name == "precomputed":
        return {
            "source_path": getattr(args, "precomputed_path", None),
            "value_kind": getattr(args, "precomputed_kind", "auto"),
            "mono_depth": bool(getattr(args, "precomputed_mono_depth", False)),
            "in_unrectified_frame": bool(getattr(args, "precomputed_in_orig_frame", False)),
            "device": args.device,
        }
    raise ValueError(f"Unsupported depth frontend: {name}")
