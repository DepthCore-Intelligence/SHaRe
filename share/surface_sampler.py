"""Dual-eye 1/4-stride FPN, iterative 3D->2D surface-vertex sampler, and pose refiner."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from share.geometry import invert_se3, project_points, transform_points
from share.mano_layer import MANO_TIP_VERTEX_IDS


def select_mano_surface_indices(
    v_template: torch.Tensor,
    n_verts: int = 64,
    seed_ids: Tuple[int, ...] = MANO_TIP_VERTEX_IDS,
) -> torch.Tensor:
    """Deterministic farthest-point sampling (FPS) on canonical MANO `v_template (778, 3)`."""
    pts = v_template.detach().float().cpu()
    total = int(pts.shape[0])
    target = max(1, min(int(n_verts), total))

    chosen = []
    for sid in seed_ids:
        if 0 <= int(sid) < total and int(sid) not in chosen:
            chosen.append(int(sid))
    if 0 not in chosen and len(chosen) < target:
        chosen.append(0)
    chosen = chosen[:target]

    dist_sq = torch.full((total,), float("inf"), dtype=torch.float32)
    for idx in chosen:
        d = ((pts - pts[idx]) ** 2).sum(dim=-1)
        dist_sq = torch.minimum(dist_sq, d)
    for idx in chosen:
        dist_sq[idx] = -1.0

    while len(chosen) < target:
        nxt = int(torch.argmax(dist_sq).item())
        chosen.append(nxt)
        d = ((pts - pts[nxt]) ** 2).sum(dim=-1)
        dist_sq = torch.minimum(dist_sq, d)
        dist_sq[nxt] = -1.0

    return torch.tensor(chosen, dtype=torch.long)


@torch.amp.autocast("cuda", enabled=False)
def uv_to_grid_norm(uv: torch.Tensor, img_hw: Tuple[int, int]) -> torch.Tensor:
    """Convert pixel coordinates `(u, v)` to normalized `grid_sample(..., align_corners=False)` coords."""
    H, W = float(img_hw[0]), float(img_hw[1])
    u = uv[..., 0].float()
    v = uv[..., 1].float()
    gx = 2.0 * (u + 0.5) / W - 1.0
    gy = 2.0 * (v + 0.5) / H - 1.0
    return torch.stack((gx, gy), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def grid_norm_to_uv(grid: torch.Tensor, img_hw: Tuple[int, int]) -> torch.Tensor:
    """Exact inverse of `uv_to_grid_norm`."""
    H, W = float(img_hw[0]), float(img_hw[1])
    u = (grid[..., 0].float() + 1.0) * 0.5 * W - 0.5
    v = (grid[..., 1].float() + 1.0) * 0.5 * H - 0.5
    return torch.stack((u, v), dim=-1)


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, groups: int = 8):
        super().__init__()
        gn = max(1, min(groups, out_ch))
        while out_ch % gn != 0 and gn > 1:
            gn -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=k // 2, bias=False),
            nn.GroupNorm(gn, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedQuarterFPN(nn.Module):
    """Shared-weight 1/4-stride CNN feature pyramid (`384x512 -> 96x128`, `C=64`)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 64):
        super().__init__()
        self.out_ch = int(out_ch)
        self.stem = nn.Sequential(_ConvGNAct(in_ch, 32, k=3, stride=1), _ConvGNAct(32, 32, k=3, stride=1))
        self.stage2 = nn.Sequential(_ConvGNAct(32, 64, k=3, stride=1), _ConvGNAct(64, 64, k=3, stride=1))
        self.stage3 = _ConvGNAct(64, 96, k=3, stride=1)
        self.stage4 = _ConvGNAct(96, 128, k=3, stride=1)

        self.lat2 = nn.Conv2d(64, out_ch, kernel_size=1)
        self.lat3 = nn.Conv2d(96, out_ch, kernel_size=1)
        self.lat4 = nn.Conv2d(128, out_ch, kernel_size=1)
        self.smooth = _ConvGNAct(out_ch, out_ch, k=3, stride=1)

    def forward_single(self, img_norm: torch.Tensor) -> torch.Tensor:
        c1 = self.stem(F.avg_pool2d(img_norm, kernel_size=2, stride=2))
        c2 = self.stage2(F.avg_pool2d(c1, kernel_size=2, stride=2))
        c3 = self.stage3(F.avg_pool2d(c2, kernel_size=2, stride=2))
        c4 = self.stage4(F.avg_pool2d(c3, kernel_size=2, stride=2))

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(p2)

    def forward(
        self,
        left_norm: torch.Tensor,
        right_norm: Optional[torch.Tensor] = None,
        has_left: Optional[torch.Tensor] = None,
        has_right: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = left_norm.shape[0]
        device = left_norm.device
        dtype = left_norm.dtype

        hl = torch.ones(B, device=device, dtype=torch.bool) if has_left is None else has_left.bool()
        l_safe = torch.nan_to_num(left_norm, nan=0.0, posinf=0.0, neginf=0.0)
        l_safe = torch.where(hl.view(B, 1, 1, 1), l_safe, torch.zeros_like(l_safe))

        if right_norm is None:
            fl = self.forward_single(l_safe)
            fl = torch.where(hl.view(B, 1, 1, 1), fl, torch.zeros_like(fl)).to(dtype)
            return fl, None

        hr = torch.ones(B, device=device, dtype=torch.bool) if has_right is None else has_right.bool()
        r_safe = torch.nan_to_num(right_norm, nan=0.0, posinf=0.0, neginf=0.0)
        r_safe = torch.where(hr.view(B, 1, 1, 1), r_safe, torch.zeros_like(r_safe))

        both = torch.cat((l_safe, r_safe), dim=0)
        feats = self.forward_single(both)
        fl, fr = feats[:B], feats[B:]
        fl = torch.where(hl.view(B, 1, 1, 1), fl, torch.zeros_like(fl)).to(dtype)
        fr = torch.where(hr.view(B, 1, 1, 1), fr, torch.zeros_like(fr)).to(dtype)
        return fl, fr


class DualEyeSurfaceSampler(nn.Module):
    """Differentiable 3D->2D dual-eye surface-vertex sampler and query cross-attention fusion.

    Projects 21 skeletal joints plus `n_surface_verts` (default 64) MANO skin vertices per hand into
    left/right 1/4-stride FPN features and metric depth residuals.
    """

    def __init__(
        self,
        mano_v_template: torch.Tensor,
        feat_ch: int = 64,
        d_model: int = 512,
        n_heads: int = 8,
        n_surface_verts: int = 64,
        img_hw: Tuple[int, int] = (384, 512),
        min_z: float = 0.05,
        dropout: float = 0.05,
        detach_ref_pts: bool = False,
    ):
        super().__init__()
        self.feat_ch = int(feat_ch)
        self.d_model = int(d_model)
        self.n_surface_verts = int(n_surface_verts)
        self.n_pts = 21 + self.n_surface_verts
        self.img_hw = tuple(img_hw)
        self.min_z = float(min_z)
        self.detach_ref_pts = bool(detach_ref_pts)

        surf_idx = select_mano_surface_indices(mano_v_template, n_verts=self.n_surface_verts)
        self.register_buffer("surf_idx", surf_idx, persistent=True)

        # Descriptor: f_L(C) + f_R(C) + (f_L - f_R)(C) + cos(1) + dz_coarse(1) + dz_fine(1)
        #   + c_warp(1) + z_val(1) + vis_L(1) + vis_R(1) + rel_xyz(3) = 3*C + 10
        in_dim = 3 * self.feat_ch + 10
        self.point_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.point_type_emb = nn.Parameter(torch.randn(1, 1, self.n_pts, d_model) * 0.02)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.joint_res_proj = nn.Linear(d_model, d_model)
        self.attn_res_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.joint_res_proj.weight)
        nn.init.zeros_(self.joint_res_proj.bias)
        nn.init.zeros_(self.attn_res_proj.weight)
        nn.init.zeros_(self.attn_res_proj.bias)
        self.gate_joint = nn.Parameter(torch.ones(1))
        self.gate_attn = nn.Parameter(torch.ones(1))

    def build_sample_points(self, joints21: torch.Tensor, verts778: torch.Tensor) -> torch.Tensor:
        """Concatenate 21 joints and subsampled surface vertices -> `(B, 2, 21 + N_surf, 3)`."""
        surf_v = verts778[:, :, self.surf_idx, :]
        return torch.cat((joints21, surf_v), dim=2)

    @torch.amp.autocast("cuda", enabled=False)
    def sample_features_and_geom(
        self,
        pts_l: torch.Tensor,
        feat_l: torch.Tensor,
        feat_r: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        Z_l_q: Optional[torch.Tensor] = None,
        m_valid_q: Optional[torch.Tensor] = None,
        c_warp_q: Optional[torch.Tensor] = None,
        has_left: Optional[torch.Tensor] = None,
        has_right: Optional[torch.Tensor] = None,
        has_stereo: Optional[torch.Tensor] = None,
        has_depth: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, _S, _P, _ = pts_l.shape
        device = pts_l.device
        Hf, Wf = feat_l.shape[-2:]
        H, W = self.img_hw
        pts = pts_l.detach().float() if self.detach_ref_pts else pts_l.float()
        pts = torch.nan_to_num(pts, nan=0.0, posinf=2.0, neginf=-2.0)

        hl = torch.ones(B, device=device, dtype=torch.bool) if has_left is None else has_left.bool()
        hr = (
            torch.zeros(B, device=device, dtype=torch.bool)
            if feat_r is None
            else (torch.ones(B, device=device, dtype=torch.bool) if has_right is None else has_right.bool())
        )
        hs = (
            (hl & hr)
            if (has_stereo is None and T_r2l is not None)
            else (torch.zeros(B, device=device, dtype=torch.bool) if has_stereo is None else has_stereo.bool())
        )
        if T_r2l is not None:
            baseline_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1)
            hs = hs & (baseline_m > 1e-4)
        else:
            hs = torch.zeros(B, device=device, dtype=torch.bool)

        # Left view projection and sampling
        uv_l = project_points(pts, K_l.float(), min_z=self.min_z)
        in_l = (
            (pts[..., 2] > self.min_z)
            & (uv_l[..., 0] >= -0.5)
            & (uv_l[..., 0] <= float(W) - 0.5)
            & (uv_l[..., 1] >= -0.5)
            & (uv_l[..., 1] <= float(H) - 0.5)
            & hl.view(B, 1, 1)
        )
        vis_l = in_l.float()
        grid_l = uv_to_grid_norm(uv_l, self.img_hw).clamp(-1.5, 1.5)

        fl_safe = torch.nan_to_num(feat_l.float(), nan=0.0, posinf=0.0, neginf=0.0)
        fl_safe = torch.where(hl.view(B, 1, 1, 1), fl_safe, torch.zeros_like(fl_safe))
        samp_l = F.grid_sample(fl_safe, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
        samp_l = samp_l.permute(0, 2, 3, 1) * vis_l.unsqueeze(-1)

        # Validity-aware depth and photometric consistency sampling
        has_depth_eff = (hs & hl) if has_depth is None else (has_depth.bool() & hl)
        if Z_l_q is not None and m_valid_q is not None:
            def _to_4d(t: Optional[torch.Tensor]) -> torch.Tensor:
                if t is None:
                    return torch.zeros((B, 1, Hf, Wf), device=device, dtype=torch.float32)
                tf = torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)
                return tf.unsqueeze(1) if tf.ndim == 3 else tf

            z_raw = _to_4d(Z_l_q)
            m_raw = _to_4d(m_valid_q).clamp(0.0, 1.0)
            cw_raw = _to_4d(c_warp_q).clamp(0.0, 1.0)
            dm_gate = has_depth_eff.float().view(B, 1, 1, 1)
            zm_in = z_raw * m_raw * dm_gate
            mm_in = m_raw * dm_gate
            cm_in = cw_raw * m_raw * dm_gate
            if zm_in.shape[-2:] != (Hf, Wf):
                zm_in = F.interpolate(zm_in, size=(Hf, Wf), mode="bilinear", align_corners=False)
                mm_in = F.interpolate(mm_in, size=(Hf, Wf), mode="bilinear", align_corners=False)
                cm_in = F.interpolate(cm_in, size=(Hf, Wf), mode="bilinear", align_corners=False)

            z_num = F.grid_sample(zm_in, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
            m_den = F.grid_sample(mm_in, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
            cw_s = F.grid_sample(cm_in, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)

            z_val_f = (m_den.permute(0, 2, 3, 1).squeeze(-1) * vis_l).clamp(0.0, 1.0)
            z_valid_bin = (z_val_f > 0.25).float()
            z_meas = z_num.permute(0, 2, 3, 1).squeeze(-1) / m_den.permute(0, 2, 3, 1).squeeze(-1).clamp_min(0.25)
            cw_val = cw_s.permute(0, 2, 3, 1).squeeze(-1) / m_den.permute(0, 2, 3, 1).squeeze(-1).clamp_min(0.25)
            cw_val = cw_val.clamp(0.0, 1.0) * z_valid_bin

            dz_raw = z_meas - pts[..., 2]
            dz_coarse = torch.tanh(dz_raw / 0.10) * z_valid_bin
            dz_fine = torch.tanh(dz_raw / 0.02) * z_valid_bin
        else:
            z_val_f = torch.zeros_like(vis_l)
            cw_val = torch.zeros_like(vis_l)
            dz_coarse = torch.zeros_like(vis_l)
            dz_fine = torch.zeros_like(vis_l)
            z_meas = torch.zeros_like(vis_l)

        # Right view projection and sampling (gated by `hs` for exact checkpoint parity)
        if feat_r is not None and K_r is not None and T_r2l is not None:
            T_l2r = invert_se3(T_r2l.float())
            pts_r = transform_points(pts, T_l2r)
            uv_r = project_points(pts_r, K_r.float(), min_z=self.min_z)
            in_r = (
                (pts_r[..., 2] > self.min_z)
                & (uv_r[..., 0] >= -0.5)
                & (uv_r[..., 0] <= float(W) - 0.5)
                & (uv_r[..., 1] >= -0.5)
                & (uv_r[..., 1] <= float(H) - 0.5)
                & hs.view(B, 1, 1)
            )
            vis_r = in_r.float()
            grid_r = uv_to_grid_norm(uv_r, self.img_hw).clamp(-1.5, 1.5)

            fr_safe = torch.nan_to_num(feat_r.float(), nan=0.0, posinf=0.0, neginf=0.0)
            fr_safe = torch.where(hs.view(B, 1, 1, 1), fr_safe, torch.zeros_like(fr_safe))
            samp_r = F.grid_sample(fr_safe, grid_r, mode="bilinear", padding_mode="zeros", align_corners=False)
            samp_r = samp_r.permute(0, 2, 3, 1) * vis_r.unsqueeze(-1)
        else:
            uv_r = torch.zeros_like(uv_l)
            vis_r = torch.zeros_like(vis_l)
            samp_r = torch.zeros_like(samp_l)

        vis_both = vis_l * vis_r
        ep_diff = (samp_l - samp_r) * vis_both.unsqueeze(-1)
        nl = torch.sqrt((samp_l * samp_l).sum(dim=-1, keepdim=True) + 1e-6)
        nr = torch.sqrt((samp_r * samp_r).sum(dim=-1, keepdim=True) + 1e-6)
        ep_cos = ((samp_l * samp_r).sum(dim=-1, keepdim=True) / (nl * nr)).squeeze(-1) * vis_both

        wrist = pts[:, :, 0:1, :]
        rel_xyz = ((pts - wrist) / 0.15).clamp(-3.0, 3.0) * (hl | hr).float().view(B, 1, 1, 1)

        desc = torch.cat(
            (
                samp_l,
                samp_r,
                ep_diff,
                ep_cos.unsqueeze(-1),
                dz_coarse.unsqueeze(-1),
                dz_fine.unsqueeze(-1),
                cw_val.unsqueeze(-1),
                z_val_f.unsqueeze(-1),
                vis_l.unsqueeze(-1),
                vis_r.unsqueeze(-1),
                rel_xyz,
            ),
            dim=-1,
        )
        return {
            "desc": desc,
            "uv_l": uv_l,
            "uv_r": uv_r,
            "vis_l": vis_l,
            "vis_r": vis_r,
            "vis_both": vis_both,
            "dz_meas_m": z_meas - pts[..., 2],
            "z_val": z_val_f,
            "ep_cos": ep_cos,
            "samp_l": samp_l,
            "samp_r": samp_r,
        }

    def forward(
        self,
        q: torch.Tensor,
        joints21: torch.Tensor,
        verts778: torch.Tensor,
        feat_l: torch.Tensor,
        feat_r: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        Z_l_q: Optional[torch.Tensor] = None,
        m_valid_q: Optional[torch.Tensor] = None,
        c_warp_q: Optional[torch.Tensor] = None,
        has_left: Optional[torch.Tensor] = None,
        has_right: Optional[torch.Tensor] = None,
        has_stereo: Optional[torch.Tensor] = None,
        has_depth: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, D = q.shape
        pts_l = self.build_sample_points(joints21, verts778)
        sampled = self.sample_features_and_geom(
            pts_l=pts_l,
            feat_l=feat_l,
            feat_r=feat_r,
            K_l=K_l,
            K_r=K_r,
            T_r2l=T_r2l,
            Z_l_q=Z_l_q,
            m_valid_q=m_valid_q,
            c_warp_q=c_warp_q,
            has_left=has_left,
            has_right=has_right,
            has_stereo=has_stereo,
            has_depth=has_depth,
        )
        desc = sampled["desc"].to(dtype=q.dtype)
        pt_tok = self.point_proj(desc) + self.point_type_emb.to(dtype=q.dtype)

        hand_tok = q[:, :2, :]
        joint_tok = q[:, 2:, :].reshape(B, 2, 21, D)

        g_j = torch.tanh(self.gate_joint).to(dtype=q.dtype)
        joint_upd = joint_tok + g_j * self.joint_res_proj(pt_tok[:, :, :21, :])

        hq = torch.cat((hand_tok.unsqueeze(2), joint_upd), dim=2).reshape(B * 2, 22, D)
        kv = pt_tok.reshape(B * 2, self.n_pts, D)
        ca, _ = self.cross_attn(self.norm_q(hq), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        g_a = torch.tanh(self.gate_attn).to(dtype=q.dtype)
        hq = hq + g_a * self.attn_res_proj(ca)
        hq = hq.reshape(B, 2, 22, D)

        q_out = torch.cat((hq[:, :, 0, :], hq[:, :, 1:, :].reshape(B, 42, D)), dim=1)
        return q_out, sampled


class PostL6SurfaceRefiner(nn.Module):
    """Iterative dual-eye surface refinement head predicting bounded pose and shape residuals."""

    def __init__(
        self,
        d_model: int = 512,
        max_steps: int = 2,
        img_hw: Tuple[int, int] = (384, 512),
        max_duv_norm: float = 0.15,
        max_dlog_z: float = 0.35,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.img_hw = tuple(img_hw)
        self.max_duv_norm = float(max_duv_norm)
        self.max_dlog_z = float(max_dlog_z)

        self.in_norm = nn.LayerNorm(d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.step_embed = nn.Parameter(torch.zeros(max(1, int(max_steps)), 1, 1, d_model))

        self.delta_t_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3))
        self.delta_go_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 6))
        self.delta_fp_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 6))
        self.delta_betas_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 10))
        for h_mod in (self.delta_t_head, self.delta_go_head, self.delta_fp_head, self.delta_betas_head):
            nn.init.zeros_(h_mod[-1].weight)
            nn.init.zeros_(h_mod[-1].bias)

    def forward_step(
        self,
        q_cur: torch.Tensor,
        step_idx: int,
        sampler: DualEyeSurfaceSampler,
        uv_cur: torch.Tensor,
        t_cam_cur: torch.Tensor,
        go_cur: torch.Tensor,
        fp_cur: torch.Tensor,
        betas_cur: torch.Tensor,
        joints21_cur: torch.Tensor,
        verts_cur: torch.Tensor,
        mano15_op_idx: torch.Tensor,
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        feat_l_q: torch.Tensor,
        feat_r_q: Optional[torch.Tensor],
        Z_l_q: Optional[torch.Tensor],
        m_valid_q: Optional[torch.Tensor],
        c_warp_q: Optional[torch.Tensor],
        has_left: torch.Tensor,
        has_right: torch.Tensor,
        has_stereo: torch.Tensor,
        has_depth: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = q_cur.shape[0]
        s_i = min(int(step_idx), self.step_embed.shape[0] - 1)
        q_in = self.in_norm(q_cur) + self.step_embed[s_i].to(dtype=q_cur.dtype)
        q_upd, _sampled = sampler(
            q=q_in,
            joints21=joints21_cur,
            verts778=verts_cur,
            feat_l=feat_l_q,
            feat_r=feat_r_q,
            K_l=K_l,
            K_r=K_r,
            T_r2l=T_r2l,
            Z_l_q=Z_l_q,
            m_valid_q=m_valid_q,
            c_warp_q=c_warp_q,
            has_left=has_left,
            has_right=has_right,
            has_stereo=has_stereo,
            has_depth=has_depth,
        )
        q_n = self.out_norm(q_upd)
        hand_tok = q_n[:, :2, :]
        joint_tok = q_n[:, 2:, :].reshape(B, 2, 21, self.d_model)
        wrist_tok = joint_tok[:, :, 0, :]
        hand_ctx = torch.cat((hand_tok, joint_tok.mean(dim=2)), dim=-1)
        wrist_ctx = torch.cat((hand_tok, wrist_tok), dim=-1)
        finger_jt = joint_tok[:, :, mano15_op_idx, :]
        finger_ctx = torch.cat((finger_jt, hand_tok.unsqueeze(2).expand(-1, -1, 15, -1)), dim=-1)

        dt = self.delta_t_head(wrist_ctx).float()
        u_new = uv_cur[..., 0].float() + self.max_duv_norm * torch.tanh(dt[..., 0])
        v_new = uv_cur[..., 1].float() + self.max_duv_norm * torch.tanh(dt[..., 1])
        z_new = (t_cam_cur[..., 2].float() * torch.exp(self.max_dlog_z * torch.tanh(dt[..., 2]))).clamp(0.06, 3.0)

        fx = K_l[:, 0, 0].float().clamp_min(1.0).unsqueeze(1)
        fy = K_l[:, 1, 1].float().clamp_min(1.0).unsqueeze(1)
        cx = K_l[:, 0, 2].float().unsqueeze(1)
        cy = K_l[:, 1, 2].float().unsqueeze(1)
        rx = (u_new * float(self.img_hw[1]) - cx) / fx
        ry = (v_new * float(self.img_hw[0]) - cy) / fy
        t_new = torch.stack((rx * z_new, ry * z_new, z_new), dim=-1)

        go_new = go_cur.float() + self.delta_go_head(hand_ctx).float()
        fp_new = fp_cur.float() + self.delta_fp_head(finger_ctx).float()
        betas_new = (betas_cur.float() + self.delta_betas_head(hand_ctx).float()).clamp(-4.0, 4.0)
        return {
            "q": q_n,
            "uv_wrist_norm": torch.stack((u_new, v_new), dim=-1),
            "t_cam": t_new,
            "go_6d": go_new,
            "fp_6d": fp_new,
            "betas": betas_new,
            "hand_tok": hand_tok,
            "joint_tok": joint_tok,
        }
