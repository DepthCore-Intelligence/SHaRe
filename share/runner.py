"""High-level video and image inference runner for SHaRe (`SHaReRunner`).

Supports:
  - Operating modes: `clean` (calibrated stereo, sparse stereo, or monocular depth frontend),
    `mono_left` (single-camera RGB fallback), `right_blackout`, `left_blackout` (canonical
    right-camera SE(3) fallback), and `auto` (per-frame `ImageQualityGate` routing).
  - Interchangeable depth frontends (`stereovit`, `fast_foundationstereo`, `s2m2`,
    `depthpro2_mono`, `precomputed`, `none`).
  - Automatic resizing with exact pinhole intrinsics scaling and optional stereo rectification
    with analytic `R_rect_L^T` un-rectification.
  - O(1)-VRAM windowed causal streaming across long videos via `TemporalState`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union
import warnings

import numpy as np
import torch
import yaml
from PIL import Image

from share.backbones import (
    PrecomputedStereoFrontend,
    SharedDINOv3DualView,
    StereoDepthFrontend,
    _cuda_amp_dtype,
    build_stereo_frontend,
)
from share.checkpoint import load_share_checkpoint, normalize_config, read_share_checkpoint
from share.geometry import _is_already_rectified, rectify_stereo_if_needed, transform_points
from share.model import ImageQualityGate, build_share_from_config

SUPPORTED_MODES = ("clean", "mono_left", "right_blackout", "left_blackout", "auto")


def validate_timestamps(timestamp_ns: np.ndarray, n_frames: int) -> np.ndarray:
    """Validate timestamps before deriving frame intervals or casting to integers."""
    ts = np.asarray(timestamp_ns)
    if ts.shape != (n_frames,) or ts.dtype.kind not in "iuf" or not np.isfinite(ts).all():
        raise ValueError(f"timestamp_ns must be a finite numeric array of shape ({n_frames},), got {ts.shape}")
    return ts


def _resize_rgb_and_k(rgb: np.ndarray, K: np.ndarray, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear resize `(H, W, 3)` RGB -> `(th, tw, 3)` and scale pinhole intrinsics `K`."""
    H, W = rgb.shape[:2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    K_out = np.asarray(K, dtype=np.float32).copy()
    if (H, W) == (th, tw):
        return np.asarray(rgb, dtype=np.uint8), K_out
    sx = float(tw) / max(float(W), 1.0)
    sy = float(th) / max(float(H), 1.0)
    out = np.asarray(
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((tw, th), Image.BILINEAR),
        dtype=np.uint8,
    )
    K_out[0, :] *= sx
    K_out[1, :] *= sy
    return out, K_out


def _prepare_clip_arrays(
    left_rgb: np.ndarray,
    right_rgb: Optional[np.ndarray],
    K_l: np.ndarray,
    K_r: Optional[np.ndarray],
    T_r2l: Optional[np.ndarray],
    target_hw: Tuple[int, int],
    mode: str,
    rectify_stereo: bool,
    allow_rectify: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Validate and resize clip arrays to `target_hw`, optionally rectifying stereo pairs."""
    l_in = np.asarray(left_rgb, dtype=np.uint8)
    if l_in.ndim != 4 or l_in.shape[0] == 0 or l_in.shape[-1] != 3:
        raise ValueError(f"Expected left_rgb of shape (N, H, W, 3) with N > 0, got {l_in.shape}")
    N = int(l_in.shape[0])
    th, tw = int(target_hw[0]), int(target_hw[1])

    Kl_raw = np.asarray(K_l, dtype=np.float32)
    if Kl_raw.shape == (3, 3):
        Kl_in = np.broadcast_to(Kl_raw[None], (N, 3, 3)).copy()
    elif Kl_raw.shape == (N, 3, 3):
        Kl_in = Kl_raw.copy()
    else:
        raise ValueError(f"Expected K_l of shape (3, 3) or ({N}, 3, 3), got {Kl_raw.shape}")
    if not np.isfinite(Kl_in).all() or not ((Kl_in[:, 0, 0] > 0.0).all() and (Kl_in[:, 1, 1] > 0.0).all()):
        raise ValueError("K_l must be finite with strictly positive focal lengths fx and fy.")

    has_r_inputs = (right_rgb is not None) and (K_r is not None) and (T_r2l is not None)
    if has_r_inputs:
        r_in = np.asarray(right_rgb, dtype=np.uint8)
        if r_in.ndim != 4 or r_in.shape[0] != N or r_in.shape[-1] != 3:
            raise ValueError(f"Expected right_rgb of shape ({N}, H, W, 3), got {r_in.shape}")
        Kr_raw = np.asarray(K_r, dtype=np.float32)
        Tr_raw = np.asarray(T_r2l, dtype=np.float32)
        if Kr_raw.shape == (3, 3):
            Kr_in = np.broadcast_to(Kr_raw[None], (N, 3, 3)).copy()
        elif Kr_raw.shape == (N, 3, 3):
            Kr_in = Kr_raw.copy()
        else:
            raise ValueError(f"Expected K_r of shape (3, 3) or ({N}, 3, 3), got {Kr_raw.shape}")
        if Tr_raw.shape == (4, 4):
            Tr_in = np.broadcast_to(Tr_raw[None], (N, 4, 4)).copy()
        elif Tr_raw.shape == (N, 4, 4):
            Tr_in = Tr_raw.copy()
        else:
            raise ValueError(f"Expected T_r2l of shape (4, 4) or ({N}, 4, 4), got {Tr_raw.shape}")
        if not np.isfinite(Kr_in).all() or not ((Kr_in[:, 0, 0] > 0.0).all() and (Kr_in[:, 1, 1] > 0.0).all()):
            raise ValueError("K_r must be finite with strictly positive focal lengths fx and fy.")
        if not np.isfinite(Tr_in).all():
            raise ValueError("T_r2l must contain finite values.")
    else:
        r_in = np.zeros_like(l_in)
        Kr_in = Kl_in.copy()
        Tr_in = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()

    do_rectify = bool(rectify_stereo) and bool(allow_rectify) and has_r_inputs

    l_out = np.empty((N, th, tw, 3), dtype=np.uint8)
    r_out = np.empty((N, th, tw, 3), dtype=np.uint8)
    Kl_out = np.empty((N, 3, 3), dtype=np.float32)
    Kr_out = np.empty((N, 3, 3), dtype=np.float32)
    Tr_out = np.empty((N, 4, 4), dtype=np.float32)
    R_rect_L = np.broadcast_to(np.eye(3, dtype=np.float32), (N, 3, 3)).copy() if do_rectify else None
    was_rect_mask = np.zeros((N,), dtype=bool) if do_rectify else None
    any_rectified = False

    for i in range(N):
        if do_rectify:
            rec = rectify_stereo_if_needed(l_in[i], r_in[i], Kl_in[i], Kr_in[i], Tr_in[i], target_hw=target_hw)
            l_out[i] = rec["img_l"]
            r_out[i] = rec["img_r"]
            Kl_out[i] = rec["K_l"]
            Kr_out[i] = rec["K_r"]
            Tr_out[i] = rec["T_r2l"]
            R_rect_L[i] = rec["R_rect_L"]
            was_rect_mask[i] = bool(rec["was_rectified"])
            any_rectified = any_rectified or bool(rec["was_rectified"])
        else:
            l_out[i], Kl_out[i] = _resize_rgb_and_k(l_in[i], Kl_in[i], target_hw)
            if has_r_inputs:
                r_out[i], Kr_out[i] = _resize_rgb_and_k(r_in[i], Kr_in[i], target_hw)
            else:
                r_out[i].fill(0)
                Kr_out[i] = Kl_out[i]
            Tr_out[i] = Tr_in[i]

    if mode == "left_blackout":
        l_out.fill(0)
    elif mode in ("right_blackout", "mono_left"):
        r_out.fill(0)

    return (
        l_out,
        r_out,
        Kl_out,
        Kr_out,
        Tr_out,
        (R_rect_L if any_rectified else None),
        Kl_in,
        (was_rect_mask if any_rectified else None),
    )


def _unrectify_outputs(
    joints_op21: np.ndarray,
    verts: np.ndarray,
    R_rect_L: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform rectified left-camera 3D predictions back to original left camera coords via `R_rect_L^T`."""
    if R_rect_L is None:
        return joints_op21, verts
    Rt = np.swapaxes(R_rect_L.astype(np.float32), -1, -2)
    j_orig = np.einsum("nij,nskj->nski", Rt, joints_op21.astype(np.float32))
    v_orig = np.einsum("nij,nskj->nski", Rt, verts.astype(np.float32))
    return j_orig, v_orig


class SHaReRunner:
    """High-level inference runner for SHaRe checkpoints with interchangeable depth frontends."""

    def __init__(
        self,
        ckpt_path: str | Path,
        mano_dir: str | Path = "assets/mano",
        device: str | torch.device = "cuda:0",
        config_path: Optional[str | Path] = None,
        dino_ckpt: Optional[str | Path] = None,
        dinov3_repo: Optional[str | Path] = None,
        stereo_backend: Optional[str] = None,
        stereo_frontend: Optional[StereoDepthFrontend] = None,
        stereo_kwargs: Optional[Union[Dict[str, Any], Callable[[str], Dict[str, Any]]]] = None,
    ):
        self.device = torch.device(device)
        ck = read_share_checkpoint(ckpt_path, map_location="cpu")
        if config_path is not None:
            self.cfg = normalize_config(yaml.safe_load(Path(config_path).read_text()))
        else:
            self.cfg = normalize_config(ck.get("config"))

        self.target_hw = (int(self.cfg.get("img_h", 384)), int(self.cfg.get("img_w", 512)))
        grid_hw = (int(self.cfg.get("grid_h", 24)), int(self.cfg.get("grid_w", 32)))

        dino = SharedDINOv3DualView(
            weights_path=dino_ckpt,
            grid_size=grid_hw,
            use_multiscale=bool(self.cfg.get("use_multiscale", True)),
            device=self.device,
            dinov3_repo=dinov3_repo,
        ).eval()
        qgate = ImageQualityGate().to(self.device).eval().requires_grad_(False)

        self.system = (
            build_share_from_config(self.cfg, mano_dir, dino_extractor=dino, quality_gate=qgate)
            .to(self.device)
            .eval()
        )
        load_info = load_share_checkpoint(
            self.system, ck, strict=True, map_location="cpu", base_dino_loaded=(dino_ckpt is not None)
        )
        self.use_qgate = bool(load_info["quality_gate_loaded"])
        self.load_info = load_info
        self._default_use_right_surface_feat = bool(self.system.head.use_right_surface_feat)
        self._default_mono_depth_override = bool(self.system.head.mono_depth_override)
        self.stereo_frontend: Optional[StereoDepthFrontend] = None
        self.stereo_backend_name: str = "none"

        if stereo_frontend is not None:
            self.set_stereo_frontend(stereo_frontend)
        else:
            backend_name = (
                stereo_backend if stereo_backend is not None else str(self.cfg.get("stereo_backend", "stereovit"))
            )
            raw_kw = stereo_kwargs(backend_name) if callable(stereo_kwargs) else (stereo_kwargs or {})
            kw: Dict[str, Any] = dict(raw_kw)
            kw.setdefault("device", self.device)
            if backend_name.lower() in ("stereovit", "stereovit_gray"):
                ssz = tuple(int(x) for x in self.cfg.get("stereo_size", [448, 560]))
                kw.setdefault("stereo_size", ssz)
                kw.setdefault("stereo_gray", bool(self.cfg.get("stereo_gray", True)))
            self.set_stereo_frontend(build_stereo_frontend(backend_name, **kw))

    def set_stereo_frontend(self, stereo_frontend: Optional[StereoDepthFrontend]) -> None:
        """Attach or hot-swap a depth frontend while keeping head monocular-depth flags synchronized."""
        if stereo_frontend is not None:
            self.stereo_frontend = stereo_frontend.to(self.device).eval()
            self.stereo_backend_name = str(getattr(self.stereo_frontend, "frontend_name", "custom"))
        else:
            self.stereo_frontend = None
            self.stereo_backend_name = "none"

        is_mono_depth = (self.stereo_frontend is not None) and bool(
            getattr(self.stereo_frontend, "is_mono_depth", False)
        )
        is_mono_only = (self.stereo_frontend is not None) and bool(
            getattr(self.stereo_frontend, "is_mono_only", False)
        )
        self.system.head.mono_depth_override = True if is_mono_depth else self._default_mono_depth_override
        self.system.head.use_right_surface_feat = False if is_mono_only else self._default_use_right_surface_feat

    @property
    def faces_left(self) -> np.ndarray:
        return self.system.head.mano.left.faces.detach().cpu().numpy()

    @property
    def faces_right(self) -> np.ndarray:
        return self.system.head.mano.right.faces.detach().cpu().numpy()

    @torch.no_grad()
    def predict_frame(
        self,
        left_rgb: np.ndarray,
        K_l: np.ndarray,
        right_rgb: Optional[np.ndarray] = None,
        K_r: Optional[np.ndarray] = None,
        T_r2l: Optional[np.ndarray] = None,
        mode: str = "clean",
        pres_thr: float = 0.5,
        rectify_stereo: bool = False,
        frame_index: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Run single-frame SHaRe inference on an `(H, W, 3)` RGB image (stereo or monocular)."""
        if frame_index is not None:
            start_idx = int(frame_index)
        elif isinstance(self.stereo_frontend, PrecomputedStereoFrontend):
            start_idx = int(self.stereo_frontend._cursor)
        else:
            start_idx = 0
        out = self.predict_clip(
            left_rgb=np.asarray(left_rgb, dtype=np.uint8)[None],
            right_rgb=None if right_rgb is None else np.asarray(right_rgb, dtype=np.uint8)[None],
            K_l=np.asarray(K_l, dtype=np.float32),
            K_r=None if K_r is None else np.asarray(K_r, dtype=np.float32),
            T_r2l=None if T_r2l is None else np.asarray(T_r2l, dtype=np.float32),
            mode=mode,
            batch_size=1,
            pres_thr=pres_thr,
            rectify_stereo=rectify_stereo,
            force_t1_bypass=True,
            _reset_cursor=False,
            _start_frame_index=start_idx,
        )
        if isinstance(self.stereo_frontend, PrecomputedStereoFrontend):
            self.stereo_frontend._cursor = max(int(self.stereo_frontend._cursor), start_idx + 1)
        return {k: v[0] for k, v in out.items()}

    @torch.no_grad()
    def predict_clip(
        self,
        left_rgb: np.ndarray,
        right_rgb: Optional[np.ndarray],
        K_l: np.ndarray,
        K_r: Optional[np.ndarray],
        T_r2l: Optional[np.ndarray],
        mode: str = "clean",
        batch_size: int = 16,
        pres_thr: float = 0.5,
        timestamp_ns: Optional[np.ndarray] = None,
        fps: Optional[float] = None,
        rectify_stereo: bool = False,
        force_t1_bypass: bool = False,
        _reset_cursor: bool = True,
        _start_frame_index: int = 0,
    ) -> Dict[str, np.ndarray]:
        """Run SHaRe on a stereo, sparse-stereo, or monocular video clip.

        Returns:
            dict with keys:
              - `joints_op21`: `(N, 2, 21, 3)` float32 metric 3D joints in left camera frame (m)
              - `verts`: `(N, 2, 778, 3)` float32 metric 778-vertex MANO meshes in left camera frame (m)
              - `valid`: `(N, 2)` bool hand presence mask (`score >= pres_thr`)
              - `score`: `(N, 2)` float32 hand presence probabilities in `[0, 1]`
        """
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")

        is_mono_depth = (self.stereo_frontend is not None) and bool(
            getattr(self.stereo_frontend, "is_mono_depth", False)
        )
        is_mono_only = (self.stereo_frontend is not None) and bool(
            getattr(self.stereo_frontend, "is_mono_only", False)
        )

        has_r_inputs = (right_rgb is not None) and (K_r is not None) and (T_r2l is not None)
        if mode == "auto" and right_rgb is not None and not has_r_inputs:
            raise ValueError("mode='auto' requires both K_r and T_r2l when right_rgb is supplied.")
        if mode == "left_blackout" and not has_r_inputs:
            raise ValueError("mode='left_blackout' requires right_rgb, K_r, and T_r2l.")
        if mode == "clean" and (not has_r_inputs) and (not is_mono_depth):
            raise ValueError(
                "mode='clean' requires stereo inputs (right_rgb, K_r, and T_r2l) unless a monocular "
                "depth frontend is active; pass mode='mono_left' for single-camera RGB inference."
            )

        # Never run stereo rectification for strict left-only inference (keeps single-camera invariance).
        allow_rectify = (mode not in ("mono_left", "right_blackout")) and (not is_mono_only)
        l_arr, r_arr, Kl_arr, Kr_arr, Tr_arr, R_rect_L, Kl_orig, was_rect_mask = _prepare_clip_arrays(
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            K_l=K_l,
            K_r=K_r,
            T_r2l=T_r2l,
            target_hw=self.target_hw,
            mode=mode,
            rectify_stereo=rectify_stereo,
            allow_rectify=allow_rectify,
        )
        N = int(len(l_arr))

        if timestamp_ns is not None:
            timestamp_ns = validate_timestamps(timestamp_ns, N)

        if (
            mode in ("clean", "auto")
            and has_r_inputs
            and (not rectify_stereo)
            and (not is_mono_only)
            and (self.stereo_frontend is not None)
        ):
            for fi_chk in range(N):
                b_i = float(np.linalg.norm(Tr_arr[fi_chk, :3, 3]))
                if b_i > 1e-4 and not _is_already_rectified(
                    self.target_hw[0],
                    self.target_hw[1],
                    Kl_arr[fi_chk],
                    Kr_arr[fi_chk],
                    Tr_arr[fi_chk],
                    target_hw=self.target_hw,
                    rot_tol=1e-3,
                    t_tol=5e-3,
                    focal_tol=5e-3,
                    cy_tol_px=1.0,
                    cx_tol_px=1.0,
                ):
                    warnings.warn(
                        f"Stereo calibration appears unrectified at frame {fi_chk} (non-identity rotation, "
                        "non-horizontal baseline, or mismatched intrinsics) while rectify_stereo=False. "
                        "Dense stereo depth expects horizontally rectified views with positive +X baseline; "
                        "pass rectify_stereo=True / --rectify-stereo for general calibrated stereo rigs.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break

        if _reset_cursor and hasattr(self.stereo_frontend, "reset_cursor"):
            self.stereo_frontend.reset_cursor(0)

        rect_ctx_attached = False
        if R_rect_L is not None and isinstance(self.stereo_frontend, PrecomputedStereoFrontend):
            if self.stereo_frontend.in_unrectified_frame:
                orig_hw = (int(np.asarray(left_rgb).shape[1]), int(np.asarray(left_rgb).shape[2]))
                self.stereo_frontend.set_rectification_context(
                    Kl_orig,
                    R_rect_L,
                    Kl_arr,
                    orig_hw=orig_hw,
                    was_rectified=was_rect_mask,
                    index_offset=_start_frame_index,
                )
                rect_ctx_attached = True
            else:
                warnings.warn(
                    "rectify_stereo=True warped unrectified RGB views while using PrecomputedStereoFrontend; "
                    "precomputed maps are assumed to already be in the rectified camera frame. If your maps "
                    "are unrectified original-camera metric depth, set in_unrectified_frame=True "
                    "(--precomputed-in-orig-frame).",
                    RuntimeWarning,
                    stacklevel=2,
                )

        try:
            # `auto` mode uses per-frame ImageQualityGate routing (`forward_routed`).
            if mode == "auto":
                vf_row = [True, False, False] if (not has_r_inputs or is_mono_only) else [True, True, True]
                j_list, v_list, s_list = [], [], []
                step = max(1, int(batch_size))
                for st in range(0, N, step):
                    ed = min(N, st + step)
                    f_idx = [_start_frame_index + k for k in range(st, ed)]
                    l_t = torch.from_numpy(l_arr[st:ed]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                    r_t = torch.from_numpy(r_arr[st:ed]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                    Kl_t = torch.from_numpy(Kl_arr[st:ed]).to(self.device)
                    Kr_t = torch.from_numpy(Kr_arr[st:ed]).to(self.device)
                    Tr_t = torch.from_numpy(Tr_arr[st:ed]).to(self.device)
                    vf_t = torch.tensor([vf_row] * (ed - st), dtype=torch.bool, device=self.device)
                    with torch.autocast("cuda", dtype=_cuda_amp_dtype(self.device), enabled=(self.device.type == "cuda")):
                        ro = self.system.forward_routed(
                            l_t,
                            r_t,
                            Kl_t,
                            Kr_t,
                            Tr_t,
                            vf_t,
                            stereo_frontend=self.stereo_frontend,
                            use_quality_gate=self.use_qgate,
                            frame_indices=f_idx,
                        )
                    j_list.append(ro["joints21"].float().cpu().numpy())
                    v_list.append(ro["verts"].float().cpu().numpy())
                    s_list.append(torch.sigmoid(ro["pres_logit"].float()).cpu().numpy())
                j_np, v_np = _unrectify_outputs(
                    np.concatenate(j_list, axis=0), np.concatenate(v_list, axis=0), R_rect_L
                )
                score = np.concatenate(s_list, axis=0)
                return {"joints_op21": j_np, "verts": v_np, "valid": (score >= float(pres_thr)), "score": score}

            # Unified windowed causal path for `clean`, `mono_left`, `right_blackout`, and `left_blackout`.
            # Keeping `force_t1_bypass=True` on this same path isolates temporal refinement cleanly.
            use_seq_lb = mode == "left_blackout"
            use_seq_rb = mode in ("right_blackout", "mono_left")
            bypass_temporal = bool(force_t1_bypass) or (not self.system.head.use_causal_pose_smoother) or (N == 1)

            # Build per-frame basis transition `dT_prev2curr` on CPU (moved per-window to keep O(1) VRAM).
            dT_all_cpu: Optional[np.ndarray] = None
            if (not bypass_temporal) and (N > 1):
                if use_seq_lb:
                    A_np = Tr_arr.astype(np.float64).copy()
                    if R_rect_L is not None:
                        Rt = np.swapaxes(R_rect_L.astype(np.float64), -1, -2)
                        A_np[:, :3, :3] = np.matmul(Rt, A_np[:, :3, :3])
                        A_np[:, :3, 3] = np.einsum("nij,nj->ni", Rt, A_np[:, :3, 3])
                    if float(np.max(np.abs(A_np[1:] - A_np[:-1]))) > 1e-6:
                        A_inv = np.broadcast_to(np.eye(4, dtype=np.float64), (N, 4, 4)).copy()
                        Rt_a = np.swapaxes(A_np[:, :3, :3], -1, -2)
                        A_inv[:, :3, :3] = Rt_a
                        A_inv[:, :3, 3] = -np.einsum("nij,nj->ni", Rt_a, A_np[:, :3, 3])
                        dT_all_cpu = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
                        dT_all_cpu[1:] = np.matmul(A_inv[1:], A_np[:-1]).astype(np.float32)
                elif R_rect_L is not None and float(np.max(np.abs(R_rect_L[1:] - R_rect_L[:-1]))) > 1e-6:
                    Rr64 = R_rect_L.astype(np.float64)
                    dT_all_cpu = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
                    dT_all_cpu[1:, :3, :3] = np.matmul(Rr64[1:], np.swapaxes(Rr64[:-1], -1, -2)).astype(np.float32)

            dt_default = 1.0 / float(fps) if (fps is not None and fps > 0) else (1.0 / 30.0)
            if timestamp_ns is not None:
                ts_raw = timestamp_ns
                if np.issubdtype(ts_raw.dtype, np.integer):
                    ts_s = (ts_raw - ts_raw[0]).astype(np.float64) * 1e-9
                else:
                    ts_f = ts_raw.astype(np.float64)
                    ts_s = (ts_f - ts_f[0]) * 1e-9
            else:
                ts_s = np.arange(N, dtype=np.float64) * dt_default

            win = max(1, int(batch_size))
            state = None
            j_list, v_list, s_list = [], [], []
            with torch.autocast("cuda", dtype=_cuda_amp_dtype(self.device), enabled=(self.device.type == "cuda")):
                for st in range(0, N, win):
                    ed = min(N, st + win)
                    f_idx = [_start_frame_index + k for k in range(st, ed)]
                    l_t = torch.from_numpy(l_arr[st:ed]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                    Kl_t = torch.from_numpy(Kl_arr[st:ed]).to(self.device)
                    ts_t = torch.from_numpy(ts_s[st:ed].astype(np.float64)).to(self.device).unsqueeze(0)
                    dT_win = None if dT_all_cpu is None else torch.from_numpy(dT_all_cpu[st:ed]).to(self.device).unsqueeze(0)

                    if use_seq_lb:
                        r_t = torch.from_numpy(r_arr[st:ed]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                        Kr_t = torch.from_numpy(Kr_arr[st:ed]).to(self.device)
                        Tr_t = torch.from_numpy(Tr_arr[st:ed]).to(self.device)
                        hs = torch.zeros(ed - st, dtype=torch.bool, device=self.device)
                        dtok_seq = self.system._extract_dino(self.system._norm(r_t)).unsqueeze(0)
                        out = self.system.forward_sequence(
                            left_seq_01=r_t.unsqueeze(0),
                            right_seq_01=None,
                            K_l_seq=Kr_t.unsqueeze(0),
                            K_r_seq=None,
                            T_r2l_seq=None,
                            geom9_seq=None,
                            Z_seq=None,
                            m_valid_seq=None,
                            dino_tok_seq=dtok_seq,
                            ts_seq_s=ts_t,
                            has_left_seq=torch.ones((1, ed - st), dtype=torch.bool, device=self.device),
                            has_right_seq=hs.unsqueeze(0),
                            has_stereo_seq=hs.unsqueeze(0),
                            init_state=None if bypass_temporal else state,
                            return_final_state=not bypass_temporal,
                            force_t1_bypass=bypass_temporal,
                            dT_prev2curr_seq=dT_win,
                        )
                        if not bypass_temporal:
                            state = out["final_state"]
                        j_w = transform_points(out["joints21"][0].float(), Tr_t)
                        v_w = transform_points(out["verts"][0].float(), Tr_t)
                        j_list.append(j_w.cpu().numpy())
                        v_list.append(v_w.cpu().numpy())
                        s_list.append(torch.sigmoid(out["pres_logit"][0].float()).cpu().numpy())
                        continue

                    if is_mono_only:
                        hs = torch.zeros(ed - st, dtype=torch.bool, device=self.device)
                        fe = self.stereo_frontend(l_t, None, Kl_t, None, None, has_stereo=hs, frame_indices=f_idx)
                        drop_right = True
                        r_t = Kr_t = Tr_t = None
                    elif use_seq_rb or (not has_r_inputs):
                        hs = torch.zeros(ed - st, dtype=torch.bool, device=self.device)
                        fe = (
                            self.stereo_frontend(l_t, None, Kl_t, None, None, has_stereo=hs, frame_indices=f_idx)
                            if (is_mono_depth and self.stereo_frontend is not None)
                            else {"geom9": None, "Z_map": None, "m_valid": None}
                        )
                        drop_right = True
                        r_t = Kr_t = Tr_t = None
                    else:
                        r_t = torch.from_numpy(r_arr[st:ed]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                        Kr_t = torch.from_numpy(Kr_arr[st:ed]).to(self.device)
                        Tr_t = torch.from_numpy(Tr_arr[st:ed]).to(self.device)
                        hs = torch.linalg.norm(Tr_t[:, :3, 3], dim=-1) > 1e-4
                        fe = (
                            self.stereo_frontend(l_t, r_t, Kl_t, Kr_t, Tr_t, has_stereo=hs, frame_indices=f_idx)
                            if self.stereo_frontend is not None
                            else {"geom9": None, "Z_map": None, "m_valid": None}
                        )
                        drop_right = False

                    dtok_seq = self.system._extract_dino(self.system._norm(l_t)).unsqueeze(0)
                    out = self.system.forward_sequence(
                        left_seq_01=l_t.unsqueeze(0),
                        right_seq_01=None if drop_right else r_t.unsqueeze(0),
                        K_l_seq=Kl_t.unsqueeze(0),
                        K_r_seq=None if drop_right else Kr_t.unsqueeze(0),
                        T_r2l_seq=None if drop_right else Tr_t.unsqueeze(0),
                        geom9_seq=None if fe["geom9"] is None else fe["geom9"].unsqueeze(0),
                        Z_seq=None if fe["Z_map"] is None else fe["Z_map"].unsqueeze(0),
                        m_valid_seq=None if fe["m_valid"] is None else fe["m_valid"].unsqueeze(0),
                        dino_tok_seq=dtok_seq,
                        ts_seq_s=ts_t,
                        has_left_seq=torch.ones((1, ed - st), dtype=torch.bool, device=self.device),
                        has_right_seq=hs.unsqueeze(0),
                        has_stereo_seq=hs.unsqueeze(0),
                        init_state=None if bypass_temporal else state,
                        return_final_state=not bypass_temporal,
                        force_t1_bypass=bypass_temporal,
                        dT_prev2curr_seq=dT_win,
                    )
                    if not bypass_temporal:
                        state = out["final_state"]
                    j_list.append(out["joints21"][0].float().cpu().numpy())
                    v_list.append(out["verts"][0].float().cpu().numpy())
                    s_list.append(torch.sigmoid(out["pres_logit"][0].float()).cpu().numpy())

            j_np, v_np = _unrectify_outputs(
                np.concatenate(j_list, axis=0), np.concatenate(v_list, axis=0), R_rect_L
            )
            score = np.concatenate(s_list, axis=0)
            return {"joints_op21": j_np, "verts": v_np, "valid": (score >= float(pres_thr)), "score": score}
        finally:
            if rect_ctx_attached and isinstance(self.stereo_frontend, PrecomputedStereoFrontend):
                self.stereo_frontend.set_rectification_context(None, None, None)


def load_checkpoint_runner(
    ckpt_path: str | Path,
    mano_dir: str | Path = "assets/mano",
    device: str | torch.device = "cuda:0",
    config_path: Optional[str | Path] = None,
    stereo_backend: Optional[str] = None,
    stereo_kwargs: Optional[Dict[str, Any]] = None,
) -> SHaReRunner:
    """Convenience factory returning an initialized `SHaReRunner`."""
    return SHaReRunner(
        ckpt_path=ckpt_path,
        mano_dir=mano_dir,
        device=device,
        config_path=config_path,
        stereo_backend=stereo_backend,
        stereo_kwargs=stereo_kwargs,
    )
