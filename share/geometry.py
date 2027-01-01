"""Stereo geometry, triangulation, Plucker ray embeddings, 9-ch metric depth tensors, and rectification."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RECT_W, RECT_H = 512, 384


@torch.amp.autocast("cuda", enabled=False)
def project_points(
    xyz: torch.Tensor,
    K: torch.Tensor,
    min_z: float = 0.02,
) -> torch.Tensor:
    """Project 3D points `(B, ..., 3)` through pinhole intrinsics `K` `(B, 3, 3)` to pixel coordinates."""
    orig_shape = xyz.shape[:-1]
    B = xyz.shape[0]
    pts = xyz.float().reshape(B, -1, 3)
    Kf = K.float()
    fx = Kf[:, 0, 0].unsqueeze(1)
    fy = Kf[:, 1, 1].unsqueeze(1)
    cx = Kf[:, 0, 2].unsqueeze(1)
    cy = Kf[:, 1, 2].unsqueeze(1)
    z = pts[..., 2].clamp_min(min_z)
    u = fx * (pts[..., 0] / z) + cx
    v = fy * (pts[..., 1] / z) + cy
    return torch.stack((u, v), dim=-1).reshape(*orig_shape, 2)


@torch.amp.autocast("cuda", enabled=False)
def transform_points(xyz: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Apply rigid SE(3) transform `T` `(B, 4, 4)` to 3D points `xyz` `(B, ..., 3)`."""
    orig_shape = xyz.shape[:-1]
    B = xyz.shape[0]
    pts = xyz.float().reshape(B, -1, 3)
    R = T[:, :3, :3].float()
    t = T[:, :3, 3].float().unsqueeze(1)
    out = torch.einsum("bij,bnj->bni", R, pts) + t
    return out.reshape(*orig_shape, 3)


@torch.amp.autocast("cuda", enabled=False)
def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Analytically invert batched SE(3) rigid matrices `(B, 4, 4)`."""
    R = T[:, :3, :3].float()
    t = T[:, :3, 3].float()
    Rt = R.transpose(-1, -2)
    t_inv = -torch.einsum("bij,bj->bi", Rt, t)
    inv = torch.eye(4, device=T.device, dtype=torch.float32).unsqueeze(0).expand(T.shape[0], -1, -1).clone()
    inv[:, :3, :3] = Rt
    inv[:, :3, 3] = t_inv
    return inv


@torch.amp.autocast("cuda", enabled=False)
def disparity_to_depth(
    disp_px: torch.Tensor,
    K_l: torch.Tensor,
    K_r: torch.Tensor,
    T_r2l: torch.Tensor,
    min_disp: float = 1e-4,
) -> torch.Tensor:
    """Convert rectified left-view disparity `(B, H, W)` or `(B, 1, H, W)` to metric depth `Z` (m).

    Non-finite disparities map strictly to `0.0` even when `cx_r != cx_l`.
    """
    B = K_l.shape[0]
    squeeze = disp_px.ndim == 3
    d_raw = disp_px.float().unsqueeze(1) if squeeze else disp_px.float()
    d_finite = torch.isfinite(d_raw)
    d = torch.where(d_finite, d_raw, torch.zeros_like(d_raw))
    fx_l = K_l[:, 0, 0].float().clamp_min(1.0).view(B, 1, 1, 1)
    dcx = (K_r[:, 0, 2].float() - K_l[:, 0, 2].float()).view(B, 1, 1, 1)
    B_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1).view(B, 1, 1, 1)
    d_eff = d + dcx
    valid_d = d_finite & (d_eff > 0.0) & (B_m > 1e-6)
    Z = torch.where(valid_d, (fx_l * B_m) / d_eff.clamp_min(min_disp), torch.zeros_like(d))
    return Z.squeeze(1) if squeeze else Z


@torch.amp.autocast("cuda", enabled=False)
def depth_to_disparity(
    depth_m: torch.Tensor,
    K_l: torch.Tensor,
    K_r: torch.Tensor,
    T_r2l: torch.Tensor,
    min_depth: float = 1e-4,
) -> torch.Tensor:
    """Convert metric left-view depth `(B, H, W)` or `(B, 1, H, W)` to rectified disparity in pixels.

    Exact inverse of `disparity_to_depth` for positive finite depths (`depth_m <= 0` maps to `0.0`).
    """
    B = K_l.shape[0]
    squeeze = depth_m.ndim == 3
    z = depth_m.float().unsqueeze(1) if squeeze else depth_m.float()
    fx_l = K_l[:, 0, 0].float().clamp_min(1.0).view(B, 1, 1, 1)
    dcx = (K_r[:, 0, 2].float() - K_l[:, 0, 2].float()).view(B, 1, 1, 1)
    B_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1).view(B, 1, 1, 1)
    valid = torch.isfinite(z) & (z > min_depth)
    d_eff = (fx_l * B_m) / z.clamp_min(min_depth)
    disp = torch.where(valid, d_eff - dcx, torch.zeros_like(z))
    return disp.squeeze(1) if squeeze else disp


@torch.amp.autocast("cuda", enabled=False)
def triangulate_stereo_points(
    uv_l: torch.Tensor,
    uv_r: torch.Tensor,
    K_l: torch.Tensor,
    K_r: torch.Tensor,
    T_r2l: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form midpoint two-view ray triangulation in Left camera coordinates (metres).

    Uses float64 cross-product Gram determinants (`||dl x dr||^2`) to avoid small-angle cancellation.
    """
    orig_shape = uv_l.shape[:-1]
    B = uv_l.shape[0]
    pl = uv_l.to(dtype=torch.float64).reshape(B, -1, 2)
    pr = uv_r.to(dtype=torch.float64).reshape(B, -1, 2)

    Kl = K_l.to(dtype=torch.float64)
    Kr = K_r.to(dtype=torch.float64)
    dl = torch.stack(
        (
            (pl[..., 0] - Kl[:, 0, 2].unsqueeze(1)) / Kl[:, 0, 0].clamp_min(1.0).unsqueeze(1),
            (pl[..., 1] - Kl[:, 1, 2].unsqueeze(1)) / Kl[:, 1, 1].clamp_min(1.0).unsqueeze(1),
            torch.ones_like(pl[..., 0]),
        ),
        dim=-1,
    )
    dl = F.normalize(dl, dim=-1, eps=1e-12)

    dr_cam = torch.stack(
        (
            (pr[..., 0] - Kr[:, 0, 2].unsqueeze(1)) / Kr[:, 0, 0].clamp_min(1.0).unsqueeze(1),
            (pr[..., 1] - Kr[:, 1, 2].unsqueeze(1)) / Kr[:, 1, 1].clamp_min(1.0).unsqueeze(1),
            torch.ones_like(pr[..., 0]),
        ),
        dim=-1,
    )
    dr_cam = F.normalize(dr_cam, dim=-1, eps=1e-12)

    R_r2l = T_r2l[:, :3, :3].to(dtype=torch.float64)
    o_r = T_r2l[:, :3, 3].to(dtype=torch.float64).unsqueeze(1)
    dr = torch.einsum("bij,bnj->bni", R_r2l, dr_cam)

    c = (dl * dr).sum(dim=-1)
    odl = (o_r * dl).sum(dim=-1)
    odr = (o_r * dr).sum(dim=-1)
    cross = torch.linalg.cross(dl, dr, dim=-1)
    denom_raw = (cross * cross).sum(dim=-1)
    b_norm = torch.linalg.norm(o_r, dim=-1)
    degen = (b_norm <= 1e-6) | (denom_raw <= 1e-12)
    denom = denom_raw.clamp_min(1e-12)
    s = (odl - c * odr) / denom
    t = (c * odl - odr) / denom
    invalid = degen | (s <= 0.0) | (t <= 0.0)

    pt_l = s.unsqueeze(-1) * dl
    pt_r = o_r + t.unsqueeze(-1) * dr
    xyz_l = torch.where(invalid.unsqueeze(-1), torch.zeros_like(pt_l), 0.5 * (pt_l + pt_r)).to(dtype=torch.float32)
    ray_gap = torch.where(
        invalid,
        torch.full_like(denom, float("inf")),
        torch.linalg.norm(pt_l - pt_r, dim=-1),
    ).to(dtype=torch.float32)
    return xyz_l.reshape(*orig_shape, 3), ray_gap.reshape(*orig_shape)


@torch.amp.autocast("cuda", enabled=False)
def build_plucker_features(
    h_grid: int,
    w_grid: int,
    img_h: int,
    img_w: int,
    K: torch.Tensor,
    T_cam2ref: torch.Tensor,
    num_freqs: int = 5,
) -> torch.Tensor:
    """Compute per-token 29-dim Plucker ray + 2D Fourier harmonic + camera intrinsic embeddings."""
    device = K.device
    B = K.shape[0]
    v = (torch.arange(h_grid, device=device, dtype=torch.float32) + 0.5) * (img_h / h_grid)
    u = (torch.arange(w_grid, device=device, dtype=torch.float32) + 0.5) * (img_w / w_grid)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uv = torch.stack((uu, vv), dim=-1).reshape(1, h_grid * w_grid, 2)

    Kf = K.float()
    fx = Kf[:, 0, 0].view(B, 1)
    fy = Kf[:, 1, 1].view(B, 1)
    cx = Kf[:, 0, 2].view(B, 1)
    cy = Kf[:, 1, 2].view(B, 1)

    rx = (uv[..., 0] - cx) / fx.clamp_min(1.0)
    ry = (uv[..., 1] - cy) / fy.clamp_min(1.0)
    rz = torch.ones_like(rx)
    d_cam = F.normalize(torch.stack((rx, ry, rz), dim=-1), dim=-1, eps=1e-8)

    R = T_cam2ref[:, :3, :3].float()
    o_ref = T_cam2ref[:, :3, 3].float()
    d_ref = torch.einsum("bij,bnj->bni", R, d_cam)
    o_exp = o_ref.unsqueeze(1).expand_as(d_ref)
    moment = torch.linalg.cross(o_exp, d_ref, dim=-1)

    uv_norm = torch.stack((uv[..., 0] / img_w, uv[..., 1] / img_h), dim=-1)
    freqs = (2.0 * math.pi) * (2.0 ** torch.arange(num_freqs, device=device, dtype=torch.float32))
    phase = uv_norm.unsqueeze(-1) * freqs.view(1, 1, 1, num_freqs)
    harm = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(2).expand(B, -1, -1)

    baseline_norm = torch.linalg.norm(o_ref, dim=-1, keepdim=True)
    meta = torch.cat(
        (
            torch.log((Kf[:, 0, 0] / img_w).clamp_min(1e-3)).unsqueeze(-1),
            torch.log((Kf[:, 1, 1] / img_h).clamp_min(1e-3)).unsqueeze(-1),
            baseline_norm,
        ),
        dim=-1,
    ).unsqueeze(1).expand(B, h_grid * w_grid, -1)

    return torch.cat((d_ref, moment, harm, meta), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def build_9ch_metric_geom(
    img_l_01: torch.Tensor,
    img_r_01: torch.Tensor,
    disp_px: torch.Tensor,
    K_l: torch.Tensor,
    K_r: torch.Tensor,
    T_r2l: torch.Tensor,
    is_stereo: torch.Tensor,
    disp_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the 9-channel metric geometry tensor from rectified stereo disparity.

    Channels: `[log_Z, (1/Z)/4, X, Y, Z, gx_log, gy_log, c_warp, m_valid]`, with channels 0..7
    zeroed wherever `m_valid == 0`. Non-finite disparities are masked invalid before warping and
    triangulation. When `disp_valid` is supplied (e.g. from metric depth converted to signed
    disparity under `cx_r != cx_l`), validity uses `disp_valid & (d_eff > 1.0)` rather than
    requiring raw `d > 1.0`.
    """
    B, _, H, W = img_l_01.shape
    device = img_l_01.device
    il_raw = img_l_01.float()
    ir_raw = img_r_01.float()
    il_finite = torch.isfinite(il_raw).all(dim=1, keepdim=True)
    il = torch.nan_to_num(il_raw, nan=0.0, posinf=0.0, neginf=0.0)
    ir = torch.nan_to_num(ir_raw, nan=0.0, posinf=0.0, neginf=0.0)
    d_raw = disp_px.float().unsqueeze(1) if disp_px.ndim == 3 else disp_px.float()
    d_finite = torch.isfinite(d_raw)
    d = torch.where(d_finite, d_raw, torch.zeros_like(d_raw))

    fx_l = K_l[:, 0, 0].float().clamp_min(1.0).view(B, 1, 1, 1)
    fy_l = K_l[:, 1, 1].float().clamp_min(1.0).view(B, 1, 1, 1)
    cx_l = K_l[:, 0, 2].float().view(B, 1, 1, 1)
    cy_l = K_l[:, 1, 2].float().view(B, 1, 1, 1)
    cx_r = K_r[:, 0, 2].float().view(B, 1, 1, 1)
    dcx = cx_r - cx_l
    B_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1).view(B, 1, 1, 1)

    u_g = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W).expand(B, 1, H, W)
    v_g = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1).expand(B, 1, H, W)

    d_eff = d + dcx
    Z_raw = (fx_l * B_m) / d_eff.clamp_min(1e-4)

    u_r = u_g - d
    in_r_fov = (u_r >= 0.0) & (u_r <= float(W - 1))
    gx_norm = 2.0 * (u_r / max(float(W - 1), 1.0)) - 1.0
    gy_norm = 2.0 * (v_g / max(float(H - 1), 1.0)) - 1.0
    grid = torch.stack((gx_norm.squeeze(1), gy_norm.squeeze(1)), dim=-1)
    ir_warp = F.grid_sample(ir, grid, mode="bilinear", padding_mode="border", align_corners=True)
    c_warp = torch.tanh((il - ir_warp).abs().mean(dim=1, keepdim=True) / 0.25)

    in_content = il_finite & (il.amax(dim=1, keepdim=True) > 1e-3)
    st_mask = (is_stereo.bool().view(B, 1, 1, 1)) & (B_m > 1e-4)
    if disp_valid is not None:
        dv = disp_valid.bool().unsqueeze(1) if disp_valid.ndim == 3 else disp_valid.bool()
        src_valid = dv & d_finite
    else:
        src_valid = d_finite & (d > 1.0)
    m_bool = (
        st_mask
        & in_content
        & in_r_fov
        & src_valid
        & (d_eff > 1.0)
        & (Z_raw >= 0.08)
        & (Z_raw <= 4.0)
        & torch.isfinite(Z_raw)
    )
    m_valid = m_bool.float()

    Z_clamped = Z_raw.clamp(0.08, 4.0)
    log_Z = torch.log(Z_clamped)
    inv_Z = (1.0 / Z_clamped) / 4.0
    X_cam = ((u_g - cx_l) / fx_l) * Z_clamped
    Y_cam = ((v_g - cy_l) / fy_l) * Z_clamped

    gx_log = torch.zeros_like(log_Z)
    gy_log = torch.zeros_like(log_Z)
    vx = m_bool[:, :, :, 1:] & m_bool[:, :, :, :-1]
    vy = m_bool[:, :, 1:, :] & m_bool[:, :, :-1, :]
    dx = torch.where(vx, log_Z[:, :, :, 1:] - log_Z[:, :, :, :-1], torch.zeros_like(log_Z[:, :, :, 1:]))
    dy = torch.where(vy, log_Z[:, :, 1:, :] - log_Z[:, :, :-1, :], torch.zeros_like(log_Z[:, :, 1:, :]))
    gx_log[:, :, :, 1:] = torch.tanh(dx / 0.25)
    gy_log[:, :, 1:, :] = torch.tanh(dy / 0.25)

    ch8_raw = torch.cat((log_Z, inv_Z, X_cam, Y_cam, Z_clamped, gx_log, gy_log, c_warp), dim=1)
    ch8 = torch.where(m_bool, ch8_raw, torch.zeros_like(ch8_raw))
    geom9 = torch.cat((ch8, m_valid), dim=1)
    Z_out = torch.where(m_bool, Z_clamped, torch.zeros_like(Z_clamped))
    return geom9, Z_out, m_valid


@torch.amp.autocast("cuda", enabled=False)
def build_9ch_metric_geom_from_depth(
    img_l_01: torch.Tensor,
    Z_m: torch.Tensor,
    K_l: torch.Tensor,
    has_depth: Optional[torch.Tensor] = None,
    c_warp_val: float = 0.15,
    z_min: float = 0.08,
    z_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the 9-channel metric geometry tensor directly from left-camera metric depth `Z_m` (m)."""
    B, _, H, W = img_l_01.shape
    device = img_l_01.device
    il_raw = img_l_01.float()
    il_finite = torch.isfinite(il_raw).all(dim=1, keepdim=True)
    il = torch.nan_to_num(il_raw, nan=0.0, posinf=0.0, neginf=0.0)
    z = Z_m.float().unsqueeze(1) if Z_m.ndim == 3 else Z_m.float()
    if z.shape[-2:] != (H, W):
        valid_src = torch.isfinite(z) & (z >= float(z_min)) & (z <= float(z_max))
        z_clean = torch.where(valid_src, z, torch.zeros_like(z))
        cov = F.interpolate(valid_src.float(), size=(H, W), mode="bilinear", align_corners=False)
        z_rs = F.interpolate(z_clean, size=(H, W), mode="bilinear", align_corners=False)
        z = torch.where(cov >= 1.0 - 1e-6, z_rs, torch.zeros_like(z_rs))

    fx_l = K_l[:, 0, 0].float().clamp_min(1.0).view(B, 1, 1, 1)
    fy_l = K_l[:, 1, 1].float().clamp_min(1.0).view(B, 1, 1, 1)
    cx_l = K_l[:, 0, 2].float().view(B, 1, 1, 1)
    cy_l = K_l[:, 1, 2].float().view(B, 1, 1, 1)

    u_g = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W).expand(B, 1, H, W)
    v_g = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1).expand(B, 1, H, W)

    in_content = il_finite & (il.amax(dim=1, keepdim=True) > 1e-3)
    hd_mask = (
        torch.ones((B, 1, 1, 1), device=device, dtype=torch.bool)
        if has_depth is None
        else has_depth.bool().view(B, 1, 1, 1)
    )
    m_bool = hd_mask & in_content & torch.isfinite(z) & (z >= float(z_min)) & (z <= float(z_max))
    m_valid = m_bool.float()

    Z_clamped = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).clamp(float(z_min), float(z_max))
    log_Z = torch.log(Z_clamped)
    inv_Z = (1.0 / Z_clamped) / 4.0
    X_cam = ((u_g - cx_l) / fx_l) * Z_clamped
    Y_cam = ((v_g - cy_l) / fy_l) * Z_clamped

    gx_log = torch.zeros_like(log_Z)
    gy_log = torch.zeros_like(log_Z)
    vx = m_bool[:, :, :, 1:] & m_bool[:, :, :, :-1]
    vy = m_bool[:, :, 1:, :] & m_bool[:, :, :-1, :]
    dx = torch.where(vx, log_Z[:, :, :, 1:] - log_Z[:, :, :, :-1], torch.zeros_like(log_Z[:, :, :, 1:]))
    dy = torch.where(vy, log_Z[:, :, 1:, :] - log_Z[:, :, :-1, :], torch.zeros_like(log_Z[:, :, 1:, :]))
    gx_log[:, :, :, 1:] = torch.tanh(dx / 0.25)
    gy_log[:, :, 1:, :] = torch.tanh(dy / 0.25)

    c_warp = torch.full_like(Z_clamped, float(c_warp_val))
    ch8_raw = torch.cat((log_Z, inv_Z, X_cam, Y_cam, Z_clamped, gx_log, gy_log, c_warp), dim=1)
    ch8 = torch.where(m_bool, ch8_raw, torch.zeros_like(ch8_raw))
    geom9 = torch.cat((ch8, m_valid), dim=1)
    Z_out = torch.where(m_bool, Z_clamped, torch.zeros_like(Z_clamped))
    return geom9, Z_out, m_valid


@torch.amp.autocast("cuda", enabled=False)
def sample_wrist_depth_and_stats(
    Z_map: torch.Tensor,
    m_valid: torch.Tensor,
    c_warp_map: torch.Tensor,
    img_cam_01: Optional[torch.Tensor],
    u_px: torch.Tensor,
    v_px: torch.Tensor,
    use_iqr_7x7_guard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample robust local wrist depth (5x5 median with 7x7 foreground-percentile guard) and 6 stats.

    Returns:
        z_surf: `(B, 2)` float32 surface depth in metres.
        surf_valid: `(B, 2)` float32 indicator in `{0, 1}`.
        stats6: `(B, 2, 6)` `[c_warp_mean, c_warp_p90, luma_mean, grad_mean, depth_iqr, valid_frac]`.
        depth_iqr: `(B, 2)` float32 local depth dispersion.
    """
    B, _, H, W = Z_map.shape
    device = Z_map.device
    b_idx25 = torch.arange(B, device=device).view(B, 1, 1).expand(B, 2, 25)
    o5 = torch.tensor([-2, -1, 0, 1, 2], device=device, dtype=torch.long)
    oy5, ox5 = torch.meshgrid(o5, o5, indexing="ij")
    ui5 = u_px.detach().round().long().unsqueeze(-1) + ox5.reshape(1, 1, 25)
    vi5 = v_px.detach().round().long().unsqueeze(-1) + oy5.reshape(1, 1, 25)
    inb5 = (ui5 >= 0) & (ui5 < W) & (vi5 >= 0) & (vi5 < H)
    ui5c = ui5.clamp(0, W - 1)
    vi5c = vi5.clamp(0, H - 1)

    z5 = Z_map[b_idx25, 0, vi5c, ui5c].float()
    m5 = (m_valid[b_idx25, 0, vi5c, ui5c] > 0.5) & inb5
    n5 = m5.sum(dim=-1)
    sv5 = (n5 >= 5).float()
    sv_frac5 = n5.float() / 25.0

    z5_sort, _ = torch.where(m5, z5, torch.full_like(z5, 1e6)).sort(dim=-1)
    n5_c = n5.clamp_min(1)
    idx_med = (n5 // 2).clamp(0, 24).unsqueeze(-1)
    idx_p25 = (n5 // 4).clamp(0, 24).unsqueeze(-1)
    idx_p75 = ((3 * n5) // 4).clamp(0, 24).unsqueeze(-1)
    z5_med = torch.gather(z5_sort, dim=-1, index=idx_med).squeeze(-1)
    z5_p25 = torch.gather(z5_sort, dim=-1, index=idx_p25).squeeze(-1)
    z5_p75 = torch.gather(z5_sort, dim=-1, index=idx_p75).squeeze(-1)
    depth_iqr = torch.where(sv5 > 0.5, (z5_p75 - z5_p25).clamp(0.0, 2.0), torch.zeros_like(z5_med))

    cw5 = c_warp_map[b_idx25, 0, vi5c, ui5c].float()
    cw_mean = torch.where(m5, cw5, torch.zeros_like(cw5)).sum(dim=-1) / n5_c.float()
    cw_mean = torch.where(sv5 > 0.5, cw_mean, torch.ones_like(cw_mean))
    cw_sort, _ = torch.where(m5, cw5, torch.full_like(cw5, 1e6)).sort(dim=-1)
    idx_p90 = ((9 * n5) // 10).clamp(0, 24).unsqueeze(-1)
    cw_p90 = torch.where(
        sv5 > 0.5,
        torch.gather(cw_sort, dim=-1, index=idx_p90).squeeze(-1).clamp(0.0, 1.0),
        torch.ones_like(cw_mean),
    )

    if img_cam_01 is not None:
        x_raw = img_cam_01.float()
        fin_img = torch.isfinite(x_raw).all(dim=1, keepdim=True)
        x = torch.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
        y_img = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx_ok = fin_img[:, :, :, 1:] & fin_img[:, :, :, :-1]
        gy_ok = fin_img[:, :, 1:, :] & fin_img[:, :, :-1, :]
        gx = F.pad(torch.where(gx_ok, (y_img[:, :, :, 1:] - y_img[:, :, :, :-1]).abs(), torch.zeros_like(y_img[:, :, :, 1:])), (0, 1, 0, 0))
        gy = F.pad(torch.where(gy_ok, (y_img[:, :, 1:, :] - y_img[:, :, :-1, :]).abs(), torch.zeros_like(y_img[:, :, 1:, :])), (0, 0, 0, 1))
        gmag = gx + gy
        fin5 = fin_img[b_idx25, 0, vi5c, ui5c]
        luma5 = y_img[b_idx25, 0, vi5c, ui5c].float()
        gmag5 = gmag[b_idx25, 0, vi5c, ui5c].float()
        inb_f = (inb5 & fin5).float()
        inb_n = inb_f.sum(dim=-1).clamp_min(1.0)
        luma_mean = (luma5 * inb_f).sum(dim=-1) / inb_n
        grad_mean = ((gmag5 * inb_f).sum(dim=-1) / inb_n * 10.0).clamp(0.0, 5.0)
    else:
        luma_mean = torch.full_like(cw_mean, 0.5)
        grad_mean = torch.full_like(cw_mean, 0.5)

    if use_iqr_7x7_guard:
        b_idx49 = torch.arange(B, device=device).view(B, 1, 1).expand(B, 2, 49)
        o7 = torch.tensor([-3, -2, -1, 0, 1, 2, 3], device=device, dtype=torch.long)
        oy7, ox7 = torch.meshgrid(o7, o7, indexing="ij")
        ui7 = u_px.detach().round().long().unsqueeze(-1) + ox7.reshape(1, 1, 49)
        vi7 = v_px.detach().round().long().unsqueeze(-1) + oy7.reshape(1, 1, 49)
        inb7 = (ui7 >= 0) & (ui7 < W) & (vi7 >= 0) & (vi7 < H)
        z7 = Z_map[b_idx49, 0, vi7.clamp(0, H - 1), ui7.clamp(0, W - 1)].float()
        m7 = (m_valid[b_idx49, 0, vi7.clamp(0, H - 1), ui7.clamp(0, W - 1)] > 0.5) & inb7
        n7 = m7.sum(dim=-1)
        sv7 = (n7 >= 8).float()
        z7_sort, _ = torch.where(m7, z7, torch.full_like(z7, 1e6)).sort(dim=-1)
        idx_p30 = ((3 * n7) // 10).clamp(0, 48).unsqueeze(-1)
        z7_p30 = torch.gather(z7_sort, dim=-1, index=idx_p30).squeeze(-1)
        use_p30 = (depth_iqr > 0.04) & (sv7 > 0.5)
        z_raw = torch.where(use_p30, z7_p30, z5_med)
        surf_valid = torch.where(use_p30, sv7, sv5)
    else:
        z_raw = z5_med
        surf_valid = sv5

    z_surf = torch.where(surf_valid > 0.5, z_raw.clamp(0.08, 3.5), torch.full_like(z_raw, 0.50))
    stats6 = torch.stack((cw_mean, cw_p90, luma_mean, grad_mean, depth_iqr, sv_frac5), dim=-1)
    return z_surf, surf_valid, stats6, depth_iqr


def _is_already_rectified(
    H: int,
    W: int,
    K_l: np.ndarray,
    K_r: np.ndarray,
    T_r2l: np.ndarray,
    target_hw: Tuple[int, int] = (384, 512),
    rot_tol: float = 1e-4,
    t_tol: float = 1e-3,
    aspect_tol: Optional[float] = None,
    focal_tol: float = 1e-3,
    cy_tol_px: float = 0.5,
    cx_tol_px: Optional[float] = 1.0,
) -> bool:
    """Return True only when stereo views are horizontally rectified with finite, matched intrinsics."""
    if not (np.isfinite(K_l).all() and np.isfinite(K_r).all() and np.isfinite(T_r2l).all()):
        return False
    if float(K_l[0, 0]) <= 0.0 or float(K_l[1, 1]) <= 0.0 or float(K_r[0, 0]) <= 0.0 or float(K_r[1, 1]) <= 0.0:
        return False
    if aspect_tol is not None:
        th, tw = target_hw
        cur_ar = float(W) / max(float(H), 1.0)
        tgt_ar = float(tw) / max(float(th), 1.0)
        if abs(cur_ar - tgt_ar) / tgt_ar > aspect_tol:
            return False
    R = T_r2l[:3, :3].astype(np.float64)
    t = T_r2l[:3, 3].astype(np.float64)
    if float(np.linalg.norm(R - np.eye(3))) > rot_tol:
        return False
    bnorm = float(np.linalg.norm(t))
    if bnorm > 1e-6:
        if t[0] <= 0.0 or (abs(t[1]) > t_tol * bnorm) or (abs(t[2]) > t_tol * bnorm):
            return False
    if abs(float(K_l[0, 1])) > 1e-3 or abs(float(K_r[0, 1])) > 1e-3:
        return False
    if abs(float(K_l[0, 0]) - float(K_r[0, 0])) / max(float(K_l[0, 0]), 1e-6) > focal_tol:
        return False
    if abs(float(K_l[1, 1]) - float(K_r[1, 1])) / max(float(K_l[1, 1]), 1e-6) > focal_tol:
        return False
    if abs(float(K_l[1, 2]) - float(K_r[1, 2])) > cy_tol_px:
        return False
    if cx_tol_px is not None and abs(float(K_l[0, 2]) - float(K_r[0, 2])) > cx_tol_px:
        return False
    return True


def warp_depth_to_rectified(
    depth_orig: np.ndarray,
    K_orig: np.ndarray,
    R_rect_L: np.ndarray,
    K_rect: np.ndarray,
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Reproject an original-left-camera metric depth map `(H_d, W_d)` into the rectified left camera.

    For each rectified pixel `(u_r, v_r)` with ray `r_rect = K_rect^-1 [u_r, v_r, 1]^T`, the
    corresponding original-camera ray is `r_orig = R_rect_L^T r_rect` and exact rectified depth is
    `Z_rect = Z_orig(u_o, v_o) / r_orig_z`.
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    z_src = np.asarray(depth_orig, dtype=np.float32)
    Ko = np.asarray(K_orig, dtype=np.float64)
    Kr = np.asarray(K_rect, dtype=np.float64)
    R = np.asarray(R_rect_L, dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(tw, dtype=np.float64), np.arange(th, dtype=np.float64))
    rx = (uu - Kr[0, 2]) / max(Kr[0, 0], 1e-6)
    ry = (vv - Kr[1, 2]) / max(Kr[1, 1], 1e-6)
    r_rect = np.stack((rx, ry, np.ones_like(rx)), axis=-1)
    r_orig = np.einsum("ij,hwj->hwi", R.T, r_rect)
    rz = r_orig[..., 2]
    valid_ray = rz > 1e-4
    rz_safe = np.where(valid_ray, rz, 1.0)
    u_o = (Ko[0, 0] * (r_orig[..., 0] / rz_safe) + Ko[0, 2]).astype(np.float32)
    v_o = (Ko[1, 1] * (r_orig[..., 1] / rz_safe) + Ko[1, 2]).astype(np.float32)
    u_o = np.where(valid_ray, u_o, -1.0).astype(np.float32)
    v_o = np.where(valid_ray, v_o, -1.0).astype(np.float32)

    z_samp = cv2.remap(
        np.nan_to_num(z_src, nan=0.0, posinf=0.0, neginf=0.0),
        u_o,
        v_o,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    ok = valid_ray & np.isfinite(z_samp) & (z_samp > 0.0)
    return np.where(ok, z_samp / rz_safe.astype(np.float32), 0.0).astype(np.float32)


def rectify_stereo_if_needed(
    img_l: np.ndarray,
    img_r: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    T_r2l: np.ndarray,
    target_hw: Tuple[int, int] = (384, 512),
    rot_tol: float = 1e-4,
    t_tol: float = 1e-3,
    aspect_tol: Optional[float] = None,
    alpha: float = 0.0,
) -> Dict[str, object]:
    """Rectify `(img_l, img_r)` to horizontal epipolar geometry at `target_hw` if needed.

    Handles unequal eye image sizes and zero-baseline inputs cleanly, validates positive horizontal
    baseline after OpenCV rectification, and returns resized views with `was_rectified=False` and
    `R_rect_L = I_3` when inputs are already horizontally rectified (regardless of aspect ratio).
    """
    H_l, W_l = img_l.shape[:2]
    H_r, W_r = img_r.shape[:2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    K_l64 = np.asarray(K_l, dtype=np.float64).copy()
    K_r64 = np.asarray(K_r, dtype=np.float64).copy()
    T_r2l64 = np.asarray(T_r2l, dtype=np.float64).copy()
    if not (np.isfinite(K_l64).all() and np.isfinite(K_r64).all() and np.isfinite(T_r2l64).all()):
        raise ValueError("rectify_stereo_if_needed received non-finite camera calibration values.")
    if K_l64[0, 0] <= 0.0 or K_l64[1, 1] <= 0.0 or K_r64[0, 0] <= 0.0 or K_r64[1, 1] <= 0.0:
        raise ValueError("rectify_stereo_if_needed requires strictly positive focal lengths fx, fy.")

    def _resize_eye(img: np.ndarray, K: np.ndarray, dst_h: int, dst_w: int) -> Tuple[np.ndarray, np.ndarray]:
        ih, iw = img.shape[:2]
        K_new = K.copy()
        if (ih, iw) == (dst_h, dst_w):
            return img, K_new
        sx, sy = float(dst_w) / max(float(iw), 1.0), float(dst_h) / max(float(ih), 1.0)
        K_new[0, :] *= sx
        K_new[1, :] *= sy
        return cv2.resize(img, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR), K_new

    bnorm = float(np.linalg.norm(T_r2l64[:3, 3]))
    # Zero-baseline pairs cannot be stereo-rectified; resize both eyes independently.
    if bnorm <= 1e-6:
        out_l, Kl_out = _resize_eye(img_l, K_l64, th, tw)
        out_r, Kr_out = _resize_eye(img_r, K_r64, th, tw)
        return {
            "img_l": out_l,
            "img_r": out_r,
            "K_l": Kl_out.astype(np.float32),
            "K_r": Kr_out.astype(np.float32),
            "T_r2l": T_r2l64.astype(np.float32),
            "R_rect_L": np.eye(3, dtype=np.float32),
            "R_rect_R": np.eye(3, dtype=np.float32),
            "was_rectified": False,
        }

    # Normalize right eye to left eye's resolution before fast-path check or cv2.stereoRectify.
    if (H_r, W_r) != (H_l, W_l):
        img_r_aligned, K_r64 = _resize_eye(img_r, K_r64, H_l, W_l)
    else:
        img_r_aligned = img_r

    if _is_already_rectified(H_l, W_l, K_l64, K_r64, T_r2l64, target_hw, rot_tol, t_tol, aspect_tol):
        out_l, Kl_out = _resize_eye(img_l, K_l64, th, tw)
        out_r, Kr_out = _resize_eye(img_r_aligned, K_r64, th, tw)
        return {
            "img_l": out_l,
            "img_r": out_r,
            "K_l": Kl_out.astype(np.float32),
            "K_r": Kr_out.astype(np.float32),
            "T_r2l": T_r2l64.astype(np.float32),
            "R_rect_L": np.eye(3, dtype=np.float32),
            "R_rect_R": np.eye(3, dtype=np.float32),
            "was_rectified": False,
        }

    R_r2l = T_r2l64[:3, :3]
    t_r2l = T_r2l64[:3, 3]
    R_l2r = R_r2l.T
    t_l2r = -R_l2r @ t_r2l

    dist_zero = np.zeros(5, dtype=np.float64)
    R1, R2, P1, P2, _Q, _roi1, _roi2 = cv2.stereoRectify(
        K_l64,
        dist_zero,
        K_r64,
        dist_zero,
        (W_l, H_l),
        R_l2r,
        t_l2r.reshape(3, 1),  # OpenCV 5 requires an explicit column vector.
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=float(alpha),
        newImageSize=(tw, th),
    )

    T_r2l_new = np.eye(4, dtype=np.float64)
    T_r2l_new[:3, :3] = R1 @ R_r2l @ R2.T
    T_r2l_new[:3, 3] = R1 @ t_r2l
    t_new = T_r2l_new[:3, 3]
    b_new = float(np.linalg.norm(t_new))
    if (
        abs(float(P2[1, 3])) > 1e-3 * max(abs(float(P2[0, 3])), 1.0)
        or t_new[0] <= 1e-6
        or abs(t_new[1]) > 1e-2 * b_new
        or abs(t_new[2]) > 1e-2 * b_new
    ):
        raise ValueError(
            "Stereo rectification did not produce a horizontal rig with positive +X baseline "
            f"(rectified t_r2l={t_new.tolist()}, P2[:,3]={P2[:, 3].tolist()}). "
            "Verify left/right camera ordering (right camera must lie along +X in left camera coords) "
            "and horizontal stereo geometry."
        )

    map1_l, map2_l = cv2.initUndistortRectifyMap(K_l64, dist_zero, R1, P1, (tw, th), cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K_r64, dist_zero, R2, P2, (tw, th), cv2.CV_32FC1)

    out_l = cv2.remap(img_l, map1_l, map2_l, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out_r = cv2.remap(img_r_aligned, map1_r, map2_r, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    return {
        "img_l": out_l,
        "img_r": out_r,
        "K_l": P1[:3, :3].copy().astype(np.float32),
        "K_r": P2[:3, :3].copy().astype(np.float32),
        "T_r2l": T_r2l_new.astype(np.float32),
        "R_rect_L": R1.astype(np.float32),
        "R_rect_R": R2.astype(np.float32),
        "was_rectified": True,
    }


def unrectify_points_and_orient(
    R_rect_L: torch.Tensor | np.ndarray,
    xyz_rect: Optional[torch.Tensor | np.ndarray] = None,
    verts_rect: Optional[torch.Tensor | np.ndarray] = None,
    global_orient_mat_rect: Optional[torch.Tensor | np.ndarray] = None,
) -> Dict[str, Optional[torch.Tensor | np.ndarray]]:
    """Rotate rectified left-camera 3D joints, vertices, and global orientation back via `R_rect_L^T`.

    Supports both single `(3, 3)` and batched `(B, 3, 3)` rectification matrices.
    """
    is_torch = (
        isinstance(xyz_rect, torch.Tensor)
        or isinstance(verts_rect, torch.Tensor)
        or isinstance(global_orient_mat_rect, torch.Tensor)
    )
    if is_torch:
        ref = (
            xyz_rect
            if isinstance(xyz_rect, torch.Tensor)
            else (verts_rect if isinstance(verts_rect, torch.Tensor) else global_orient_mat_rect)
        )
        R = torch.as_tensor(R_rect_L, dtype=ref.dtype, device=ref.device)
        Rt = R.transpose(-1, -2)

        def _rot_pts_t(pts: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if pts is None:
                return None
            if R.ndim == 2:
                return torch.einsum("ij,...j->...i", Rt, pts)
            return torch.einsum("bij,b...j->b...i", Rt, pts)

        def _rot_mat_t(mat: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if mat is None:
                return None
            if R.ndim == 2:
                return torch.einsum("ij,...jk->...ik", Rt, mat)
            return torch.einsum("bij,b...jk->b...ik", Rt, mat)

        return {
            "xyz": _rot_pts_t(xyz_rect),
            "verts": _rot_pts_t(verts_rect),
            "global_orient_mat": _rot_mat_t(global_orient_mat_rect),
        }

    R = np.asarray(R_rect_L, dtype=np.float64)
    Rt = np.swapaxes(R, -1, -2)

    def _rot_pts_np(pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if pts is None:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        if R.ndim == 2:
            out = np.einsum("ij,...j->...i", Rt, arr)
        else:
            out = np.einsum("bij,b...j->b...i", Rt, arr)
        return out.astype(np.asarray(pts).dtype)

    def _rot_mat_np(mat: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if mat is None:
            return None
        arr = np.asarray(mat, dtype=np.float64)
        if R.ndim == 2:
            out = np.einsum("ij,...jk->...ik", Rt, arr)
        else:
            out = np.einsum("bij,b...jk->b...ik", Rt, arr)
        return out.astype(np.asarray(mat).dtype)

    return {
        "xyz": _rot_pts_np(xyz_rect),
        "verts": _rot_pts_np(verts_rect),
        "global_orient_mat": _rot_mat_np(global_orient_mat_rect),
    }
