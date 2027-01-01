"""SHaRe core architecture: global metric decoder, dual-eye surface refiner, and causal temporal refiner."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from share.geometry import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_plucker_features,
    sample_wrist_depth_and_stats,
    transform_points,
)
from share.mano_layer import (
    DualHandMANO,
    MANO15_TO_OPENPOSE_IDX,
    fast_dual_mano_forward,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
)
from share.point_first_head import PointFirstUncertaintyHead
from share.surface_sampler import DualEyeSurfaceSampler, PostL6SurfaceRefiner, SharedQuarterFPN
from share.temporal_smoother import CausalPoseResidualSmoother, TemporalState, transform_temporal_state


class ImageQualityGate(nn.Module):
    """Per-eye visual quality gate for automatic stereo / single-eye fallback routing."""

    def __init__(self):
        super().__init__()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("lap_k", lap, persistent=False)

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=4, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(70),
            nn.Linear(70, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def extract_physics_stats(self, img01: torch.Tensor) -> torch.Tensor:
        x = img01.float()
        y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        B = y.shape[0]
        yf = y.reshape(B, -1)
        mean_l = yf.mean(dim=-1)
        std_l = yf.std(dim=-1)
        p95_l = torch.quantile(yf, 0.95, dim=-1)

        lap_hi = F.conv2d(y, self.lap_k, padding=1).abs()
        y_dn = F.avg_pool2d(y, kernel_size=4, stride=4)
        lap_lo = F.conv2d(y_dn, self.lap_k, padding=1).abs()
        e_hi = lap_hi.mean(dim=(1, 2, 3))
        e_lo = lap_lo.mean(dim=(1, 2, 3))
        lap_log = torch.log1p(e_hi * 100.0)
        hf_ratio = (e_hi / (e_lo + 1e-4)).clamp(0.0, 10.0)

        gx = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
        gy = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
        gmag = (gx[:, :, :-1, :] + gy[:, :, :, :-1]).reshape(B, -1)
        grad_p95 = torch.log1p(torch.quantile(gmag, 0.95, dim=-1) * 50.0)
        return torch.stack((mean_l, std_l, p95_l, lap_log, hf_ratio, grad_p95), dim=-1)

    def forward(self, img01: torch.Tensor) -> torch.Tensor:
        x = img01.float()
        stats = self.extract_physics_stats(x)
        f = self.conv(x)
        avg_f = f.mean(dim=(2, 3))
        max_f = f.amax(dim=(2, 3))
        feat = torch.cat((stats, avg_f, max_f), dim=-1)
        return self.mlp(feat).squeeze(-1)


class PatchConvGeoEncoder(nn.Module):
    """4-stage stride-16 CNN encoding the 9-ch metric geometry tensor into spatial tokens."""

    def __init__(self, in_ch: int = 9, d_model: int = 512, grid_hw: Tuple[int, int] = (24, 32)):
        super().__init__()
        self.grid_hw = tuple(grid_hw)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.Conv2d(256, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, d_model),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, geom9: torch.Tensor) -> torch.Tensor:
        f = self.stem(geom9.float())
        if f.shape[-2:] != self.grid_hw:
            f = F.interpolate(f, size=self.grid_hw, mode="bilinear", align_corners=False)
        B, D, Hg, Wg = f.shape
        return self.out_proj(f.permute(0, 2, 3, 1).reshape(B, Hg * Wg, D))


class P1DecoderBlock(nn.Module):
    """Pre-norm Transformer decoder block with SDPA self-attention and cross-attention."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.05):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_proj = nn.Linear(d_model, d_model)

        self.norm2_q = nn.LayerNorm(d_model)
        self.norm2_kv = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_proj = nn.Linear(d_model, d_model)

        hidden = int(d_model * mlp_ratio)
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.drop_p = float(dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        mem: torch.Tensor,
        mem_valid_mask: Optional[torch.Tensor] = None,
        mem_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Q, D = q.shape
        M = mem.shape[1]
        H, hd = self.n_heads, self.head_dim
        dp = self.drop_p if self.training else 0.0

        qn = self.norm1(q)
        qkv = self.self_qkv(qn).reshape(B, Q, 3, H, hd).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=dp)
        sa = sa.transpose(1, 2).reshape(B, Q, D)
        q = q + self.drop(self.self_proj(sa))

        qn2 = self.norm2_q(q)
        mn = self.norm2_kv(mem)
        cq = self.cross_q(qn2).reshape(B, Q, H, hd).transpose(1, 2)
        ckv = self.cross_kv(mn).reshape(B, M, 2, H, hd).permute(2, 0, 3, 1, 4)
        attn_mask = None
        if mem_attn_bias is not None:
            attn_mask = mem_attn_bias.to(dtype=cq.dtype)
        elif mem_valid_mask is not None:
            attn_mask = mem_valid_mask[:, None, None, :]
        ca = F.scaled_dot_product_attention(cq, ckv[0], ckv[1], attn_mask=attn_mask, dropout_p=dp)
        ca = ca.transpose(1, 2).reshape(B, Q, D)
        q = q + self.drop(self.cross_proj(ca))

        q = q + self.mlp(self.norm3(q))
        return q


class SHaReHandHead(nn.Module):
    """SHaRe global 44-query decoder, dual-eye surface refiner, Point-First head, and causal temporal refiner."""

    def __init__(
        self,
        mano_left_path: str | Path,
        mano_right_path: str | Path,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        dino_dim: int = 1024,
        img_hw: Tuple[int, int] = (384, 512),
        grid_hw: Tuple[int, int] = (24, 32),
        use_surface_sampler: bool = True,
        use_right_surface_feat: bool = True,
        mono_depth_override: bool = False,
        fpn_ch: int = 64,
        n_surface_verts: int = 64,
        surface_refine_steps: int = 2,
        detach_ref_pts: bool = False,
        use_point_first: bool = True,
        use_kabsch_orient: bool = True,
        kabsch_detach: bool = True,
        kabsch_blend_residual: bool = True,
        prune_kabsch: bool = True,
        detach_pf_root: bool = True,
        use_causal_pose_smoother: bool = True,
        smoother_max_alpha: float = 0.70,
        smoother_max_dt_s: float = 0.08,
        use_depth_conf_head: bool = True,
        depth_conf_soft_floor: float = -4.6,
        use_aux_joints: bool = True,
        use_go_eye6: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.img_hw = tuple(img_hw)
        self.grid_hw = tuple(grid_hw)
        self.use_surface_sampler = bool(use_surface_sampler)
        self.use_right_surface_feat = bool(use_right_surface_feat)
        self.mono_depth_override = bool(mono_depth_override)
        self.surface_refine_steps = int(surface_refine_steps)
        self.use_point_first = bool(use_point_first)
        self.use_causal_pose_smoother = bool(use_causal_pose_smoother)
        self.use_depth_conf_head = bool(use_depth_conf_head)
        self.depth_conf_soft_floor = float(depth_conf_soft_floor)
        self.use_aux_joints = bool(use_aux_joints)
        self.use_go_eye6 = bool(use_go_eye6)

        self.dino_proj = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, d_model))
        self.mode_embed = nn.Parameter(torch.zeros(2, d_model))
        self.left_mem_norm = nn.LayerNorm(d_model)
        self.plucker_proj = nn.Sequential(nn.Linear(29, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.geo_encoder = PatchConvGeoEncoder(in_ch=9, d_model=d_model, grid_hw=grid_hw)
        self.mask_depth = nn.Parameter(torch.zeros(1, 1, d_model))

        self.queries = nn.Parameter(torch.randn(1, 44, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [P1DecoderBlock(d_model=d_model, n_heads=n_heads, mlp_ratio=4.0, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.mano = DualHandMANO(mano_left_path, mano_right_path)
        self._parents_l = tuple(int(p) for p in self.mano.left.parents.tolist())
        self._parents_r = tuple(int(p) for p in self.mano.right.parents.tolist())
        self.register_buffer("eye6", DualHandMANO.identity_rot6d().view(1, 1, 1, 6), persistent=False)
        self.register_buffer("mano15_op_idx", torch.tensor(MANO15_TO_OPENPOSE_IDX, dtype=torch.long), persistent=False)

        self.presence_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.t_cam_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 5))
        self.global_orient_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 6))
        self.finger_pose_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 6))
        self.betas_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 10))
        nn.init.zeros_(self.finger_pose_head[-1].weight)
        nn.init.zeros_(self.finger_pose_head[-1].bias)
        if self.use_go_eye6:
            nn.init.zeros_(self.global_orient_head[-1].weight)
            nn.init.zeros_(self.global_orient_head[-1].bias)
            nn.init.zeros_(self.betas_head[-1].weight)
            nn.init.zeros_(self.betas_head[-1].bias)
        nn.init.normal_(self.t_cam_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.t_cam_head[-1].bias)
        self.t_cam_head[-1].bias.data[4] = 2.0

        if self.use_aux_joints:
            self.aux_joint_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        else:
            self.aux_joint_head = None

        if self.use_depth_conf_head:
            self.depth_conf_head = nn.Sequential(
                nn.LayerNorm(d_model * 2 + 7),
                nn.Linear(d_model * 2 + 7, 256),
                nn.GELU(),
                nn.Linear(256, 2),
            )
            nn.init.normal_(self.depth_conf_head[-1].weight, std=1e-3)
            self.depth_conf_head[-1].bias.data.copy_(torch.tensor([-4.2, -3.5]))
        else:
            self.depth_conf_head = None

        if self.use_surface_sampler:
            self.quarter_fpn = SharedQuarterFPN(in_ch=3, out_ch=fpn_ch)
            self.surface_sampler = DualEyeSurfaceSampler(
                mano_v_template=self.mano.right.v_template,
                feat_ch=fpn_ch,
                d_model=d_model,
                n_heads=n_heads,
                n_surface_verts=n_surface_verts,
                img_hw=img_hw,
                dropout=dropout,
                detach_ref_pts=detach_ref_pts,
            )
            self.surface_refiner = (
                PostL6SurfaceRefiner(
                    d_model=d_model,
                    max_steps=max(self.surface_refine_steps, 2),
                    img_hw=img_hw,
                )
                if self.surface_refine_steps > 0
                else None
            )
        else:
            self.quarter_fpn = None
            self.surface_sampler = None
            self.surface_refiner = None

        if self.use_point_first:
            self.point_first_head = PointFirstUncertaintyHead(
                mano=self.mano,
                d_model=d_model,
                use_kabsch_orient=use_kabsch_orient,
                kabsch_detach=kabsch_detach,
                kabsch_blend_residual=kabsch_blend_residual,
                prune_kabsch=prune_kabsch,
                detach_pf_root=detach_pf_root,
            )
        else:
            self.point_first_head = None

        if self.use_causal_pose_smoother:
            self.pose_smoother = CausalPoseResidualSmoother(
                d_model=d_model,
                max_alpha=smoother_max_alpha,
                max_dt_s=smoother_max_dt_s,
            )
        else:
            self.pose_smoother = None

    def _compute_view_flags(
        self,
        B: int,
        device: torch.device,
        img_r_norm: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        m_valid: Optional[torch.Tensor],
        has_left: Optional[torch.Tensor],
        has_right: Optional[torch.Tensor],
        has_stereo: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hl = torch.ones(B, device=device, dtype=torch.bool) if has_left is None else has_left.bool()
        hr = (
            torch.zeros(B, device=device, dtype=torch.bool)
            if img_r_norm is None
            else (torch.ones(B, device=device, dtype=torch.bool) if has_right is None else has_right.bool())
        )
        if has_stereo is None:
            if T_r2l is not None:
                b_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1)
                hs = hl & hr & (b_m > 1e-4)
            elif m_valid is not None:
                hs = m_valid.sum(dim=(1, 2, 3)) > 16.0
            else:
                hs = torch.zeros(B, device=device, dtype=torch.bool)
        else:
            hs = has_stereo.bool()
            if T_r2l is not None:
                hs = hs & (torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1) > 1e-4)
        if m_valid is not None:
            has_m = m_valid.sum(dim=(1, 2, 3)) > 16.0
            has_depth = (hl & has_m) if self.mono_depth_override else (hs & has_m)
        else:
            has_depth = torch.zeros(B, device=device, dtype=torch.bool)
        return hl, hr, hs, has_depth

    def _build_global_memory(
        self,
        dino_tok: torch.Tensor,
        K_l: torch.Tensor,
        geom9: Optional[torch.Tensor],
        has_depth: torch.Tensor,
    ) -> torch.Tensor:
        B, Hg, Wg, _ = dino_tok.shape
        N = Hg * Wg
        device = dino_tok.device
        t_rgb = self.dino_proj(dino_tok.reshape(B, N, -1))
        mode_emb = torch.where(
            has_depth.view(B, 1, 1),
            self.mode_embed[1].view(1, 1, -1),
            self.mode_embed[0].view(1, 1, -1),
        )
        vis_sum = t_rgb + mode_emb
        if geom9 is not None:
            t_geo_raw = self.geo_encoder(geom9)
            t_geo = torch.where(has_depth.view(B, 1, 1), t_geo_raw, self.mask_depth.expand(B, N, -1))
            vis_sum = vis_sum + t_geo
        else:
            vis_sum = vis_sum + self.mask_depth.expand(B, N, -1)
        eye4 = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        pl = self.plucker_proj(
            build_plucker_features(Hg, Wg, self.img_hw[0], self.img_hw[1], K_l, eye4).reshape(B, N, -1)
        )
        return self.left_mem_norm(vis_sum) + pl

    def _precompute_fpn_and_qmaps(
        self,
        img_l_norm: Optional[torch.Tensor],
        img_r_norm: Optional[torch.Tensor],
        geom9: Optional[torch.Tensor],
        Z_map: Optional[torch.Tensor],
        m_valid: Optional[torch.Tensor],
        hl: torch.Tensor,
        hr: torch.Tensor,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        feat_l_q, feat_r_q = None, None
        c_warp_map = geom9[:, 7:8, :, :] if geom9 is not None else None
        Z_l_q, m_valid_q, c_warp_q = Z_map, m_valid, c_warp_map
        if self.use_surface_sampler and img_l_norm is not None:
            feat_l_q, feat_r_q = self.quarter_fpn(
                img_l_norm,
                img_r_norm if (self.use_right_surface_feat and img_r_norm is not None) else None,
                has_left=hl,
                has_right=hr,
            )
            q_hw = feat_l_q.shape[-2:]
            if Z_map is not None and m_valid is not None and (Z_map.shape[-2:] != q_hw or m_valid.shape[-2:] != q_hw):
                m_f = m_valid.float().clamp(0.0, 1.0)
                z_num = F.interpolate(
                    torch.nan_to_num(Z_map.float(), 0.0) * m_f, size=q_hw, mode="bilinear", align_corners=False
                )
                m_den = F.interpolate(m_f, size=q_hw, mode="bilinear", align_corners=False)
                m_valid_q = (m_den > 0.25).float()
                Z_l_q = torch.where(m_valid_q > 0.5, z_num / m_den.clamp_min(0.25), torch.zeros_like(z_num))
                if c_warp_map is not None:
                    c_num = F.interpolate(
                        torch.nan_to_num(c_warp_map.float(), 0.0) * m_f,
                        size=q_hw,
                        mode="bilinear",
                        align_corners=False,
                    )
                    c_warp_q = torch.where(m_valid_q > 0.5, c_num / m_den.clamp_min(0.25), torch.zeros_like(c_num))
            elif c_warp_map is not None and c_warp_map.shape[-2:] != q_hw:
                c_warp_q = F.interpolate(c_warp_map.float(), size=q_hw, mode="bilinear", align_corners=False)
        return feat_l_q, feat_r_q, Z_l_q, m_valid_q, c_warp_q

    def _decode_coarse_state(
        self,
        q_raw: torch.Tensor,
        geom9: Optional[torch.Tensor],
        Z_map: Optional[torch.Tensor],
        m_valid: Optional[torch.Tensor],
        K_cam: torch.Tensor,
        img_cam_01: Optional[torch.Tensor],
        has_depth: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = q_raw.shape[0]
        q = self.final_norm(q_raw)

        hand_tok = q[:, :2, :]
        joint_tok = q[:, 2:, :].reshape(B, 2, 21, self.d_model)
        wrist_tok = joint_tok[:, :, 0, :]
        hand_ctx = torch.cat((hand_tok, joint_tok.mean(dim=2)), dim=-1)
        wrist_ctx = torch.cat((hand_tok, wrist_tok), dim=-1)

        pres_logit = self.presence_head(hand_ctx).squeeze(-1).float()
        raw_t = self.t_cam_head(wrist_ctx).float()

        fx = K_cam[:, 0, 0].float().clamp_min(1.0)
        fy = K_cam[:, 1, 1].float().clamp_min(1.0)
        cx = K_cam[:, 0, 2].float()
        cy = K_cam[:, 1, 2].float()

        u_norm = 0.5 + 0.5 * raw_t[..., 0]
        v_norm = 0.5 + 0.5 * raw_t[..., 1]
        u_px = u_norm * float(self.img_hw[1])
        v_px = v_norm * float(self.img_hw[0])
        rx = (u_px - cx.unsqueeze(1)) / fx.unsqueeze(1)
        ry = (v_px - cy.unsqueeze(1)) / fy.unsqueeze(1)

        f_scale = (torch.sqrt(fx * fy) / 210.0).clamp(0.4, 2.5).unsqueeze(1)
        z_mono = (f_scale * 0.55 * torch.exp(raw_t[..., 3].clamp(-2.5, 2.0))).clamp(0.06, 3.0)

        log_sigma_st = None
        log_sigma_mo = None
        if Z_map is not None and m_valid is not None and geom9 is not None:
            c_warp_map = geom9[:, 7:8, :, :]
            z_surf, surf_valid, stats6, depth_iqr = sample_wrist_depth_and_stats(
                Z_map, m_valid, c_warp_map, img_cam_01, u_px, v_px, use_iqr_7x7_guard=True
            )
            dz = 0.025 + 0.08 * torch.tanh(raw_t[..., 2])
            z_rgbd = (z_surf.detach() + dz).clamp(0.06, 3.0)
            if self.depth_conf_head is not None:
                dz_gap = torch.log((z_rgbd.detach() - z_mono.detach()).abs() + 0.005).unsqueeze(-1)
                conf_in = torch.cat((wrist_ctx.float(), stats6.detach(), dz_gap), dim=-1)
                with torch.amp.autocast("cuda", enabled=False):
                    ls_raw = self.depth_conf_head(conf_in.float())
                lo = self.depth_conf_soft_floor
                ls = (lo + F.softplus(ls_raw - lo)).clamp_max(0.0)
                log_sigma_st = ls[..., 0]
                log_sigma_mo = ls[..., 1]
                hand_blend = torch.sigmoid(2.0 * (log_sigma_mo - log_sigma_st))
                w_rgbd = has_depth.float().unsqueeze(1) * surf_valid * hand_blend
                w_iso = w_rgbd.detach()
                z_init = w_iso * z_rgbd + (1.0 - w_iso) * z_mono
            else:
                hand_blend = torch.sigmoid(raw_t[..., 4])
                w_rgbd = has_depth.float().unsqueeze(1) * surf_valid * hand_blend
                z_init = w_rgbd * z_rgbd + (1.0 - w_rgbd) * z_mono
        else:
            z_surf = torch.full_like(z_mono, 0.50)
            surf_valid = torch.zeros_like(z_mono)
            depth_iqr = torch.zeros_like(z_mono)
            z_rgbd = z_mono
            hand_blend = torch.zeros_like(z_mono)
            w_rgbd = torch.zeros_like(z_mono)
            z_init = z_mono

        t_cam_init = torch.stack((rx * z_init, ry * z_init, z_init), dim=-1)
        go_6d_raw = self.global_orient_head(hand_ctx).float()
        if self.use_go_eye6:
            go_6d_raw = go_6d_raw + self.eye6.squeeze(2).float()
        finger_jt = joint_tok[:, :, self.mano15_op_idx, :]
        finger_ctx = torch.cat((finger_jt, hand_tok.unsqueeze(2).expand(-1, -1, 15, -1)), dim=-1)
        fp_6d = self.finger_pose_head(finger_ctx).float() + self.eye6.float()
        betas_raw = self.betas_head(hand_ctx).float().clamp(-4.0, 4.0)

        if self.point_first_head is not None and self.surface_refiner is None:
            pf_out = self.point_first_head(
                hand_tok=hand_tok,
                joint_tok=joint_tok,
                t_cam_init=t_cam_init,
                go_6d_fallback=go_6d_raw,
                fp_6d=fp_6d,
                betas_raw=betas_raw,
                pres_logit=pres_logit,
            )
            out = {
                **pf_out,
                "pres_logit": pres_logit,
                "go_6d_raw": go_6d_raw,
                "hand_tok": hand_tok,
                "joint_tok": joint_tok,
                "q_final": q,
                "z_mono": z_mono,
                "z_rgbd": z_rgbd,
                "z_surf": z_surf,
                "surf_valid": surf_valid,
                "stereo_active": has_depth.float(),
                "depth_iqr": depth_iqr,
                "hand_blend": hand_blend,
                "g_eff": w_rgbd,
                "uv_wrist_norm": torch.stack((u_norm, v_norm), dim=-1),
            }
            if log_sigma_st is not None:
                out["log_sigma_st"] = log_sigma_st
                out["log_sigma_mo"] = log_sigma_mo
            return out

        rot6d = torch.cat((go_6d_raw.unsqueeze(2), fp_6d), dim=2)
        mano_out = fast_dual_mano_forward(
            self.mano, self._parents_l, self._parents_r, rot6d, betas_raw, t_cam_init, wrist_centered=True
        )
        out = {
            "verts": mano_out["verts"],
            "joints21": mano_out["joints21"],
            "pres_logit": pres_logit,
            "rot6d": rot6d,
            "rotmats": mano_out["rotmats"],
            "betas": betas_raw,
            "betas_raw": betas_raw,
            "t_cam": t_cam_init,
            "mano_cam_trans": mano_out["mano_cam_trans"],
            "go_6d_raw": go_6d_raw,
            "hand_tok": hand_tok,
            "joint_tok": joint_tok,
            "q_final": q,
            "z_mono": z_mono,
            "z_rgbd": z_rgbd,
            "z_surf": z_surf,
            "surf_valid": surf_valid,
            "stereo_active": has_depth.float(),
            "depth_iqr": depth_iqr,
            "hand_blend": hand_blend,
            "g_eff": w_rgbd,
            "uv_wrist_norm": torch.stack((u_norm, v_norm), dim=-1),
        }
        if log_sigma_st is not None:
            out["log_sigma_st"] = log_sigma_st
            out["log_sigma_mo"] = log_sigma_mo
        return out

    def precompute_postl6_batch(
        self,
        dino_tok: torch.Tensor,
        img_l_norm: torch.Tensor,
        img_r_norm: Optional[torch.Tensor],
        K_l: torch.Tensor,
        T_r2l: Optional[torch.Tensor],
        geom9: Optional[torch.Tensor],
        Z_map: Optional[torch.Tensor],
        m_valid: Optional[torch.Tensor],
        img_cam_01: Optional[torch.Tensor],
        has_left: Optional[torch.Tensor],
        has_right: Optional[torch.Tensor],
        has_stereo: Optional[torch.Tensor],
    ) -> Dict[str, object]:
        """Frame-independent batched precompute for surface refinement and temporal rollout."""
        B = dino_tok.shape[0]
        device = dino_tok.device
        hl, hr, hs, has_depth = self._compute_view_flags(
            B, device, img_r_norm, T_r2l, m_valid, has_left, has_right, has_stereo
        )
        mem = self._build_global_memory(dino_tok, K_l, geom9, has_depth)
        feat_l_q, feat_r_q, Z_l_q, m_valid_q, c_warp_q = self._precompute_fpn_and_qmaps(
            img_l_norm, img_r_norm, geom9, Z_map, m_valid, hl, hr
        )
        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, mem)
        coarse_out = self._decode_coarse_state(q, geom9, Z_map, m_valid, K_l, img_cam_01, has_depth)
        return {
            "coarse_out": coarse_out,
            "feat_l_q": feat_l_q,
            "feat_r_q": feat_r_q,
            "Z_l_q": Z_l_q,
            "m_valid_q": m_valid_q,
            "c_warp_q": c_warp_q,
            "hl": hl,
            "hr": hr,
            "hs": hs,
            "has_depth": has_depth,
        }

    def _run_postl6_refiner(
        self,
        out: Dict[str, torch.Tensor],
        feat_l_q: torch.Tensor,
        feat_r_q: Optional[torch.Tensor],
        Z_l_q: Optional[torch.Tensor],
        m_valid_q: Optional[torch.Tensor],
        c_warp_q: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        hl: torch.Tensor,
        hr: torch.Tensor,
        hs: torch.Tensor,
        has_depth: Optional[torch.Tensor] = None,
        temporal_state: Optional[TemporalState] = None,
        ts_curr_s: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        q_cur = out["q_final"]
        uv_cur = out["uv_wrist_norm"]
        t_cur = out["t_cam"]
        r6_0 = out["rot6d"]
        go_cur, fp_cur = r6_0[:, :, 0], r6_0[:, :, 1:]
        bt_cur = out["betas"]
        j_cur, v_cur = out["joints21"], out["verts"]

        fast_eval = not self.training
        can_skip_last_ref_mano = fast_eval and (self.point_first_head is not None)
        for r_i in range(self.surface_refine_steps):
            ref = self.surface_refiner.forward_step(
                q_cur=q_cur,
                step_idx=r_i,
                sampler=self.surface_sampler,
                uv_cur=uv_cur,
                t_cam_cur=t_cur,
                go_cur=go_cur,
                fp_cur=fp_cur,
                betas_cur=bt_cur,
                joints21_cur=j_cur,
                verts_cur=v_cur,
                mano15_op_idx=self.mano15_op_idx,
                K_l=K_l,
                K_r=K_r,
                T_r2l=T_r2l,
                feat_l_q=feat_l_q,
                feat_r_q=feat_r_q,
                Z_l_q=Z_l_q,
                m_valid_q=m_valid_q,
                c_warp_q=c_warp_q,
                has_left=hl,
                has_right=hr,
                has_stereo=hs,
                has_depth=has_depth,
            )
            r6_cur = torch.cat((ref["go_6d"].unsqueeze(2), ref["fp_6d"]), dim=2)
            q_cur, uv_cur, t_cur = ref["q"], ref["uv_wrist_norm"], ref["t_cam"]
            go_cur, fp_cur, bt_cur = ref["go_6d"], ref["fp_6d"], ref["betas"]
            if can_skip_last_ref_mano and (r_i == self.surface_refine_steps - 1):
                out.update(
                    {
                        "rot6d": r6_cur,
                        "betas": bt_cur,
                        "betas_raw": bt_cur,
                        "t_cam": t_cur,
                        "go_6d_raw": go_cur,
                        "hand_tok": ref["hand_tok"],
                        "joint_tok": ref["joint_tok"],
                        "q_final": q_cur,
                        "uv_wrist_norm": uv_cur,
                    }
                )
            else:
                m_cur = fast_dual_mano_forward(
                    self.mano, self._parents_l, self._parents_r, r6_cur, bt_cur, t_cur, wrist_centered=True
                )
                j_cur, v_cur = m_cur["joints21"], m_cur["verts"]
                out.update(
                    {
                        "verts": v_cur,
                        "joints21": j_cur,
                        "rot6d": r6_cur,
                        "rotmats": m_cur["rotmats"],
                        "betas": bt_cur,
                        "betas_raw": bt_cur,
                        "t_cam": t_cur,
                        "mano_cam_trans": m_cur["mano_cam_trans"],
                        "go_6d_raw": go_cur,
                        "hand_tok": ref["hand_tok"],
                        "joint_tok": ref["joint_tok"],
                        "q_final": q_cur,
                        "uv_wrist_norm": uv_cur,
                    }
                )

        will_run_smoother = (self.pose_smoother is not None) and (temporal_state is not None)
        skip_pf_mano = fast_eval and will_run_smoother
        if self.point_first_head is not None:
            pf_out = self.point_first_head(
                hand_tok=out["hand_tok"],
                joint_tok=out["joint_tok"],
                t_cam_init=out["t_cam"],
                go_6d_fallback=out["go_6d_raw"],
                fp_6d=out["rot6d"][:, :, 1:],
                betas_raw=out["betas"],
                pres_logit=out["pres_logit"],
                j_anchor_rr=None,
                skip_mano=skip_pf_mano,
            )
            out.update(pf_out)

        if will_run_smoother:
            hand_ctx_sm = torch.cat((out["hand_tok"], out["joint_tok"].mean(dim=2)), dim=-1)
            t_sm, r6_sm, _act = self.pose_smoother(
                t_curr=out["t_cam"],
                rotmats_curr=out["rotmats"],
                rot6d_curr=out["rot6d"],
                hand_ctx=hand_ctx_sm,
                pres_logit_curr=out["pres_logit"],
                state=temporal_state,
                dT_prev2curr=None,
                ts_curr_s=ts_curr_s,
                log_sigma_j=out.get("log_sigma_j"),
                return_any_bool=False,
            )
            m_sm = fast_dual_mano_forward(
                self.mano, self._parents_l, self._parents_r, r6_sm.float(), out["betas"].float(), t_sm.float(), wrist_centered=True
            )
            out.update(
                {
                    "verts": m_sm["verts"],
                    "joints21": m_sm["joints21"],
                    "rot6d": r6_sm,
                    "rotmats": m_sm["rotmats"],
                    "t_cam": t_sm,
                    "mano_cam_trans": m_sm["mano_cam_trans"],
                }
            )
        return out

    def forward_single_cam(
        self,
        dino_tok: torch.Tensor,
        img_l_norm: Optional[torch.Tensor],
        img_r_norm: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor] = None,
        T_r2l: Optional[torch.Tensor] = None,
        geom9: Optional[torch.Tensor] = None,
        Z_map: Optional[torch.Tensor] = None,
        m_valid: Optional[torch.Tensor] = None,
        img_cam_01: Optional[torch.Tensor] = None,
        has_left: Optional[torch.Tensor] = None,
        has_right: Optional[torch.Tensor] = None,
        has_stereo: Optional[torch.Tensor] = None,
        temporal_state: Optional[TemporalState] = None,
        ts_curr_s: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = dino_tok.shape[0]
        device = dino_tok.device
        hl, hr, hs, has_depth = self._compute_view_flags(
            B, device, img_r_norm, T_r2l, m_valid, has_left, has_right, has_stereo
        )
        mem = self._build_global_memory(dino_tok, K_l, geom9, has_depth)
        feat_l_q, feat_r_q, Z_l_q, m_valid_q, c_warp_q = self._precompute_fpn_and_qmaps(
            img_l_norm, img_r_norm, geom9, Z_map, m_valid, hl, hr
        )

        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, mem)
        out = self._decode_coarse_state(q, geom9, Z_map, m_valid, K_l, img_cam_01, has_depth)

        if self.use_surface_sampler and self.surface_refiner is not None and feat_l_q is not None:
            return self._run_postl6_refiner(
                out=out,
                feat_l_q=feat_l_q,
                feat_r_q=feat_r_q,
                Z_l_q=Z_l_q,
                m_valid_q=m_valid_q,
                c_warp_q=c_warp_q,
                K_l=K_l,
                K_r=K_r,
                T_r2l=T_r2l,
                hl=hl,
                hr=hr,
                hs=hs,
                has_depth=has_depth,
                temporal_state=temporal_state,
                ts_curr_s=ts_curr_s,
            )
        return out


class SHaReSystem(nn.Module):
    """Unified SHaRe inference system combining DINOv3-L, SHaReHandHead, and ImageQualityGate."""

    def __init__(
        self,
        dino_extractor: Optional[nn.Module],
        head: SHaReHandHead,
        quality_gate: Optional[ImageQualityGate] = None,
    ):
        super().__init__()
        self.dino = dino_extractor
        self.head = head
        self.quality_gate = quality_gate if quality_gate is not None else ImageQualityGate()
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _norm(self, img01: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(img01.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return (x - self.im_mean) / self.im_std

    def _extract_dino(self, img_norm: torch.Tensor) -> torch.Tensor:
        if self.dino is None:
            raise RuntimeError("`dino_extractor` is required unless precomputed `dino_tok` is supplied.")
        if hasattr(self.dino, "extract_single"):
            return self.dino.extract_single(img_norm)
        return self.dino(img_norm, img_norm)[0]

    def _validate_hw(self, tensor: Optional[torch.Tensor], name: str) -> None:
        if tensor is None:
            return
        exp = (int(self.head.img_hw[0]), int(self.head.img_hw[1]))
        got = tuple(int(x) for x in tensor.shape[-2:])
        if got != exp:
            raise ValueError(
                f"SHaReSystem expected `{name}` spatial size {exp} matching configured intrinsics, "
                f"got {got}. Resize images and scale K accordingly (or use `SHaReRunner`)."
            )

    @staticmethod
    def _call_frontend_with_indices(
        stereo_frontend,
        left_01: torch.Tensor,
        right_01: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor],
        T_r2l: Optional[torch.Tensor],
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        supports_indices = False
        if frame_indices is not None:
            try:
                sig = inspect.signature(stereo_frontend.forward if isinstance(stereo_frontend, nn.Module) else stereo_frontend)
                supports_indices = "frame_indices" in sig.parameters
            except (TypeError, ValueError):
                supports_indices = False
        if supports_indices:
            return stereo_frontend(left_01, right_01, K_l, K_r, T_r2l, frame_indices=frame_indices)
        return stereo_frontend(left_01, right_01, K_l, K_r, T_r2l)

    def forward(
        self,
        left_01: torch.Tensor,
        right_01: Optional[torch.Tensor],
        K_l: torch.Tensor,
        K_r: Optional[torch.Tensor] = None,
        T_r2l: Optional[torch.Tensor] = None,
        geom9: Optional[torch.Tensor] = None,
        Z_map: Optional[torch.Tensor] = None,
        m_valid: Optional[torch.Tensor] = None,
        dino_tok: Optional[torch.Tensor] = None,
        ts_seq_s: Optional[torch.Tensor] = None,
        valid_t_seq: Optional[torch.Tensor] = None,
        has_left: Optional[torch.Tensor] = None,
        has_right: Optional[torch.Tensor] = None,
        has_stereo: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch single-frame `(B, 3, H, W)` or sequence `(B, T, 3, H, W)` forward pass."""
        if left_01.ndim == 5:
            return self.forward_sequence(
                left_seq_01=left_01,
                right_seq_01=right_01,
                K_l_seq=K_l,
                K_r_seq=K_r,
                T_r2l_seq=T_r2l,
                geom9_seq=geom9,
                Z_seq=Z_map,
                m_valid_seq=m_valid,
                dino_tok_seq=dino_tok,
                ts_seq_s=ts_seq_s,
                valid_t_seq=valid_t_seq,
                has_left_seq=has_left,
                has_right_seq=has_right,
                has_stereo_seq=has_stereo,
            )
        self._validate_hw(left_01, "left_01")
        self._validate_hw(right_01, "right_01")
        self._validate_hw(geom9, "geom9")
        il_n = self._norm(left_01)
        ir_n = None if right_01 is None else self._norm(right_01)
        dt = self._extract_dino(il_n) if dino_tok is None else dino_tok
        return self.head.forward_single_cam(
            dino_tok=dt,
            img_l_norm=il_n,
            img_r_norm=ir_n,
            K_l=K_l,
            K_r=K_r,
            T_r2l=T_r2l,
            geom9=geom9,
            Z_map=Z_map,
            m_valid=m_valid,
            img_cam_01=left_01,
            has_left=has_left,
            has_right=has_right,
            has_stereo=has_stereo,
        )

    @staticmethod
    def _update_temporal_state(
        t_cam: torch.Tensor,
        rot6d: torch.Tensor,
        pres_logit: torch.Tensor,
        ts_s: torch.Tensor,
        prev_state: Optional[TemporalState],
        valid_mask: Optional[torch.Tensor] = None,
        dT_prev2curr: Optional[torch.Tensor] = None,
    ) -> TemporalState:
        B = t_cam.shape[0]
        device = t_cam.device
        out_valid = torch.ones(B, device=device, dtype=torch.bool) if valid_mask is None else valid_mask.bool().to(device)
        vel_t = torch.zeros((B, 2, 3), device=device, dtype=torch.float32)
        if prev_state is not None:
            st_p = (
                transform_temporal_state(prev_state, dT_prev2curr.float())
                if dT_prev2curr is not None
                else prev_state
            )
            dt_v64 = ts_s.to(dtype=torch.float64) - st_p.ts_s.to(dtype=torch.float64)
            prev_hv = st_p.pres_logit.detach().float() >= 0.0
            curr_hv = pres_logit.detach().float() >= 0.0
            ok_v = (st_p.valid.bool() & out_valid & (dt_v64 > 0.0) & (dt_v64 <= 0.25)).unsqueeze(1) & prev_hv & curr_hv
            dt_v = dt_v64.float()
            v_est = ((t_cam.float() - st_p.t_cam.float()) / dt_v.clamp(0.01, 0.5).view(B, 1, 1)).clamp(-3.0, 3.0)
            vel_t = torch.where(ok_v.unsqueeze(-1), v_est, vel_t)
        return TemporalState(
            t_cam=t_cam.float(),
            rotmats_g=rot6d_to_rotmat(rot6d[:, :, 0].float()),
            pres_logit=pres_logit.float(),
            ts_s=ts_s.to(dtype=torch.float64),
            valid=out_valid,
            vel_t=vel_t,
            fp_6d=rot6d[:, :, 1:].float(),
        )

    def forward_sequence(
        self,
        left_seq_01: torch.Tensor,
        right_seq_01: Optional[torch.Tensor],
        K_l_seq: torch.Tensor,
        K_r_seq: Optional[torch.Tensor] = None,
        T_r2l_seq: Optional[torch.Tensor] = None,
        geom9_seq: Optional[torch.Tensor] = None,
        Z_seq: Optional[torch.Tensor] = None,
        m_valid_seq: Optional[torch.Tensor] = None,
        dino_tok_seq: Optional[torch.Tensor] = None,
        ts_seq_s: Optional[torch.Tensor] = None,
        valid_t_seq: Optional[torch.Tensor] = None,
        has_left_seq: Optional[torch.Tensor] = None,
        has_right_seq: Optional[torch.Tensor] = None,
        has_stereo_seq: Optional[torch.Tensor] = None,
        init_state: Optional[TemporalState] = None,
        return_final_state: bool = False,
        force_t1_bypass: bool = False,
        dT_prev2curr_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Causal streaming rollout over `T` frames with batched spatial inference."""
        self._validate_hw(left_seq_01, "left_seq_01")
        self._validate_hw(right_seq_01, "right_seq_01")
        self._validate_hw(geom9_seq, "geom9_seq")
        B, T, _, H, W = left_seq_01.shape
        device = left_seq_01.device
        if ts_seq_s is None:
            rel_t = torch.arange(T, device=device, dtype=torch.float64).unsqueeze(0).expand(B, T) / 30.0
            if init_state is not None:
                base_t = torch.where(
                    init_state.valid.bool().to(device),
                    init_state.ts_s.to(device=device, dtype=torch.float64) + (1.0 / 30.0),
                    torch.zeros(B, device=device, dtype=torch.float64),
                ).unsqueeze(1)
                ts_seq_s = base_t + rel_t
            else:
                ts_seq_s = rel_t
        else:
            ts_seq_s = ts_seq_s.to(device=device, dtype=torch.float64)

        dtok_all = dino_tok_seq
        if dtok_all is None:
            l_flat = self._norm(left_seq_01.reshape(B * T, 3, H, W))
            dtok_flat = self._extract_dino(l_flat)
            dtok_all = dtok_flat.reshape(B, T, *dtok_flat.shape[1:])

        N_tot = B * T
        il_n_all = self._norm(left_seq_01.reshape(N_tot, 3, H, W))
        ir_n_all = None if right_seq_01 is None else self._norm(right_seq_01.reshape(N_tot, 3, H, W))
        Kl_all = K_l_seq.reshape(N_tot, 3, 3)
        Kr_all = None if K_r_seq is None else K_r_seq.reshape(N_tot, 3, 3)
        Tr_all = None if T_r2l_seq is None else T_r2l_seq.reshape(N_tot, 4, 4)
        g9_all = None if geom9_seq is None else geom9_seq.reshape(N_tot, *geom9_seq.shape[2:])
        zm_all = None if Z_seq is None else Z_seq.reshape(N_tot, *Z_seq.shape[2:])
        mv_all = None if m_valid_seq is None else m_valid_seq.reshape(N_tot, *m_valid_seq.shape[2:])
        il01_all = left_seq_01.reshape(N_tot, 3, H, W)
        hl_all = None if has_left_seq is None else has_left_seq.reshape(N_tot)
        hr_all = None if has_right_seq is None else has_right_seq.reshape(N_tot)
        hs_all = None if has_stereo_seq is None else has_stereo_seq.reshape(N_tot)
        dt_all = dtok_all.reshape(N_tot, *dtok_all.shape[2:])

        chunk = N_tot if self.training else min(N_tot, 32)
        c_r6, c_bt, c_tcam, c_uv, c_pres, c_hctx = [], [], [], [], [], []
        c_zm, c_zr, c_sv = [], [], []
        c_lsj = []
        has_pf = self.head.point_first_head is not None
        has_refiner = self.head.use_surface_sampler and (self.head.surface_refiner is not None)

        for s in range(0, N_tot, chunk):
            e = min(N_tot, s + chunk)
            pre = self.head.precompute_postl6_batch(
                dino_tok=dt_all[s:e],
                img_l_norm=il_n_all[s:e],
                img_r_norm=None if ir_n_all is None else ir_n_all[s:e],
                K_l=Kl_all[s:e],
                T_r2l=None if Tr_all is None else Tr_all[s:e],
                geom9=None if g9_all is None else g9_all[s:e],
                Z_map=None if zm_all is None else zm_all[s:e],
                m_valid=None if mv_all is None else mv_all[s:e],
                img_cam_01=il01_all[s:e],
                has_left=None if hl_all is None else hl_all[s:e],
                has_right=None if hr_all is None else hr_all[s:e],
                has_stereo=None if hs_all is None else hs_all[s:e],
            )
            co = pre["coarse_out"]
            q_c = co["q_final"]
            uv_c = co["uv_wrist_norm"]
            t_c = co["t_cam"]
            r6_0 = co["rot6d"]
            go_c, fp_c = r6_0[:, :, 0], r6_0[:, :, 1:]
            bt_c = co["betas"]
            j_c, v_c = co["joints21"], co["verts"]
            hand_tok_c = co["hand_tok"]
            joint_tok_c = co["joint_tok"]

            if has_refiner and pre["feat_l_q"] is not None:
                for r_i in range(self.head.surface_refine_steps):
                    ref = self.head.surface_refiner.forward_step(
                        q_cur=q_c,
                        step_idx=r_i,
                        sampler=self.head.surface_sampler,
                        uv_cur=uv_c,
                        t_cam_cur=t_c,
                        go_cur=go_c,
                        fp_cur=fp_c,
                        betas_cur=bt_c,
                        joints21_cur=j_c,
                        verts_cur=v_c,
                        mano15_op_idx=self.head.mano15_op_idx,
                        K_l=Kl_all[s:e],
                        K_r=None if Kr_all is None else Kr_all[s:e],
                        T_r2l=None if Tr_all is None else Tr_all[s:e],
                        feat_l_q=pre["feat_l_q"],
                        feat_r_q=pre["feat_r_q"],
                        Z_l_q=pre["Z_l_q"],
                        m_valid_q=pre["m_valid_q"],
                        c_warp_q=pre["c_warp_q"],
                        has_left=pre["hl"],
                        has_right=pre["hr"],
                        has_stereo=pre["hs"],
                        has_depth=pre["has_depth"],
                    )
                    r6_c = torch.cat((ref["go_6d"].unsqueeze(2), ref["fp_6d"]), dim=2)
                    q_c, uv_c, t_c = ref["q"], ref["uv_wrist_norm"], ref["t_cam"]
                    go_c, fp_c, bt_c = ref["go_6d"], ref["fp_6d"], ref["betas"]
                    hand_tok_c, joint_tok_c = ref["hand_tok"], ref["joint_tok"]
                    if r_i < self.head.surface_refine_steps - 1:
                        m_c = fast_dual_mano_forward(
                            self.head.mano, self.head._parents_l, self.head._parents_r, r6_c, bt_c, t_c, wrist_centered=True
                        )
                        j_c, v_c = m_c["joints21"], m_c["verts"]

                c_hctx.append(torch.cat((hand_tok_c, joint_tok_c.mean(dim=2)), dim=-1))
                if has_pf:
                    pf_c = self.head.point_first_head(
                        hand_tok=hand_tok_c,
                        joint_tok=joint_tok_c,
                        t_cam_init=t_c,
                        go_6d_fallback=go_c,
                        fp_6d=fp_c,
                        betas_raw=bt_c,
                        pres_logit=co["pres_logit"],
                        j_anchor_rr=None,
                        skip_mano=True,
                    )
                    c_r6.append(pf_c["rot6d"])
                    c_bt.append(pf_c["betas"])
                    c_tcam.append(pf_c["t_cam"])
                    c_lsj.append(pf_c["log_sigma_j"])
                else:
                    c_r6.append(torch.cat((go_c.unsqueeze(2), fp_c), dim=2))
                    c_bt.append(bt_c.float())
                    c_tcam.append(t_c.float())
            else:
                c_hctx.append(torch.cat((hand_tok_c, joint_tok_c.mean(dim=2)), dim=-1))
                c_r6.append(co["rot6d"])
                c_bt.append(co["betas"])
                c_tcam.append(co["t_cam"])
                if has_pf and "log_sigma_j" in co:
                    c_lsj.append(co["log_sigma_j"])

            c_uv.append(uv_c)
            c_pres.append(co["pres_logit"])
            c_zm.append(co["z_mono"])
            c_zr.append(co["z_rgbd"])
            c_sv.append(co["surf_valid"])

        r6_bt = torch.cat(c_r6, dim=0).reshape(B, T, 2, 16, 6)
        bt_bt = torch.cat(c_bt, dim=0).reshape(B, T, 2, 10).float()
        tcam_bt = torch.cat(c_tcam, dim=0).reshape(B, T, 2, 3).float()
        uv_bt = torch.cat(c_uv, dim=0).reshape(B, T, 2, 2)
        pres_bt = torch.cat(c_pres, dim=0).reshape(B, T, 2).float()
        hctx_bt = torch.cat(c_hctx, dim=0).reshape(B, T, 2, -1)
        zm_bt = torch.cat(c_zm, dim=0).reshape(B, T, 2)
        zr_bt = torch.cat(c_zr, dim=0).reshape(B, T, 2)
        sv_bt = torch.cat(c_sv, dim=0).reshape(B, T, 2)
        lsj_bt = torch.cat(c_lsj, dim=0).reshape(B, T, 2, 21) if c_lsj else None

        sm_state: Optional[TemporalState] = None if force_t1_bypass else init_state
        run_smoother = (self.head.pose_smoother is not None) and (not force_t1_bypass) and (T > 1 or init_state is not None)
        if run_smoother:
            rm_in_bt = rot6d_to_rotmat(r6_bt.float())
            sm_t_list: List[torch.Tensor] = []
            sm_r6_list: List[torch.Tensor] = []
            for t_i in range(T):
                st_in = sm_state
                vt_i = None if valid_t_seq is None else valid_t_seq[:, t_i].bool().to(device)
                dT_i = None if dT_prev2curr_seq is None else dT_prev2curr_seq[:, t_i]
                if st_in is not None and vt_i is not None:
                    st_in = TemporalState(
                        t_cam=st_in.t_cam,
                        rotmats_g=st_in.rotmats_g,
                        pres_logit=st_in.pres_logit,
                        ts_s=st_in.ts_s,
                        valid=st_in.valid & vt_i,
                        vel_t=None
                        if st_in.vel_t is None
                        else torch.where(vt_i.view(B, 1, 1), st_in.vel_t, torch.zeros_like(st_in.vel_t)),
                        fp_6d=st_in.fp_6d,
                    )
                ts_i = ts_seq_s[:, t_i]
                pres_i = pres_bt[:, t_i].float()
                if st_in is not None:
                    t_sm, r6_sm, _act = self.head.pose_smoother(
                        t_curr=tcam_bt[:, t_i],
                        rotmats_curr=rm_in_bt[:, t_i],
                        rot6d_curr=r6_bt[:, t_i],
                        hand_ctx=hctx_bt[:, t_i],
                        pres_logit_curr=pres_i,
                        state=st_in,
                        dT_prev2curr=dT_i,
                        ts_curr_s=ts_i,
                        log_sigma_j=None if lsj_bt is None else lsj_bt[:, t_i],
                        return_any_bool=False,
                    )
                else:
                    t_sm = tcam_bt[:, t_i].float()
                    r6_sm = r6_bt[:, t_i].float()
                sm_state = self._update_temporal_state(
                    t_sm, r6_sm, pres_i, ts_i, st_in, valid_mask=vt_i, dT_prev2curr=dT_i
                )
                sm_t_list.append(t_sm.float())
                sm_r6_list.append(r6_sm.float())
            tcam_bt = torch.stack(sm_t_list, dim=1)
            r6_bt = torch.stack(sm_r6_list, dim=1)
        elif return_final_state:
            vt_last = None if valid_t_seq is None else valid_t_seq[:, -1].bool().to(device)
            dT_last = None if dT_prev2curr_seq is None else dT_prev2curr_seq[:, -1]
            sm_state = self._update_temporal_state(
                tcam_bt[:, -1],
                r6_bt[:, -1],
                pres_bt[:, -1],
                ts_seq_s[:, -1],
                sm_state,
                valid_mask=vt_last,
                dT_prev2curr=dT_last,
            )

        r6_f = r6_bt.reshape(N_tot, 2, 16, 6)
        bt_f = bt_bt.reshape(N_tot, 2, 10)
        tc_f = tcam_bt.reshape(N_tot, 2, 3)
        m_v, m_j, m_rm = [], [], []
        for s in range(0, N_tot, chunk):
            e = min(N_tot, s + chunk)
            mo = fast_dual_mano_forward(
                self.head.mano, self.head._parents_l, self.head._parents_r, r6_f[s:e], bt_f[s:e], tc_f[s:e], wrist_centered=True
            )
            m_v.append(mo["verts"])
            m_j.append(mo["joints21"])
            m_rm.append(mo["rotmats"])

        out: Dict[str, torch.Tensor] = {
            "verts": torch.cat(m_v, dim=0).reshape(B, T, 2, 778, 3),
            "joints21": torch.cat(m_j, dim=0).reshape(B, T, 2, 21, 3),
            "pres_logit": pres_bt,
            "rot6d": r6_bt,
            "rotmats": torch.cat(m_rm, dim=0).reshape(B, T, 2, 16, 3, 3),
            "betas": bt_bt,
            "t_cam": tcam_bt,
            "z_mono": zm_bt,
            "z_rgbd": zr_bt,
            "surf_valid": sv_bt,
            "uv_wrist_norm": uv_bt,
        }
        if lsj_bt is not None:
            out["log_sigma_j"] = lsj_bt
        if return_final_state:
            out["final_state"] = sm_state
        return out

    @torch.no_grad()
    def forward_routed(
        self,
        left_01: torch.Tensor,
        right_01: torch.Tensor,
        K_l: torch.Tensor,
        K_r: torch.Tensor,
        T_r2l: torch.Tensor,
        view_flags: torch.Tensor,
        stereo_frontend=None,
        use_quality_gate: bool = True,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single-frame automatic routing across stereo, left-only monocular, and right-only SE(3) fallback."""
        self._validate_hw(left_01, "left_01")
        self._validate_hw(right_01, "right_01")
        B, _, H, W = left_01.shape
        device = left_01.device
        vf = view_flags.bool()
        has_l, has_r, has_s = vf[:, 0], vf[:, 1], vf[:, 2]
        b_m = torch.linalg.norm(T_r2l[:, :3, 3].float(), dim=-1)
        has_rig = has_s & (b_m > 1e-4)

        if use_quality_gate:
            ql_logit = self.quality_gate(torch.nan_to_num(left_01, nan=0.0, posinf=0.0, neginf=0.0))
            qr_logit = self.quality_gate(torch.nan_to_num(right_01, nan=0.0, posinf=0.0, neginf=0.0))
            obs_l = has_l & (ql_logit >= 0.0)
            obs_r = has_r & (qr_logit >= 0.0)
        else:
            obs_l, obs_r = has_l, has_r

        is_mono_only = (stereo_frontend is not None) and bool(getattr(stereo_frontend, "is_mono_only", False))
        is_mono_depth = (stereo_frontend is not None) and bool(getattr(stereo_frontend, "is_mono_depth", False))
        is_stereo = obs_l & obs_r & has_rig & (not is_mono_only)
        is_mono_r = (~obs_l) & obs_r
        is_mono_l = obs_l & (~is_stereo)
        is_none = (~obs_l) & (~obs_r)

        # Keep sequential precomputed frontends synchronized even when frames are routed to mono.
        eff_indices: Optional[List[int]] = None
        if frame_indices is not None:
            eff_indices = [int(i) for i in frame_indices]
        elif stereo_frontend is not None and hasattr(stereo_frontend, "_cursor"):
            cur = int(getattr(stereo_frontend, "_cursor"))
            eff_indices = list(range(cur, cur + B))
            stereo_frontend._cursor = cur + B

        out_verts = torch.zeros((B, 2, 778, 3), device=device, dtype=torch.float32)
        out_j21 = torch.zeros((B, 2, 21, 3), device=device, dtype=torch.float32)
        out_pres = torch.full((B, 2), -20.0, device=device, dtype=torch.float32)
        out_r6 = torch.zeros((B, 2, 16, 6), device=device, dtype=torch.float32)
        out_rm = torch.zeros((B, 2, 16, 3, 3), device=device, dtype=torch.float32)
        out_bt = torch.zeros((B, 2, 10), device=device, dtype=torch.float32)
        out_tc = torch.zeros((B, 2, 3), device=device, dtype=torch.float32)
        out_ge = torch.zeros((B, 2), device=device, dtype=torch.float32)
        out_hb = torch.zeros((B, 2), device=device, dtype=torch.float32)
        out_sv = torch.zeros((B, 2), device=device, dtype=torch.float32)
        out_zm = torch.zeros((B, 2), device=device, dtype=torch.float32)
        out_zr = torch.zeros((B, 2), device=device, dtype=torch.float32)
        out_route = torch.full((B,), 3, device=device, dtype=torch.long)  # 0=stereo, 1=mono_l, 2=mono_r, 3=none

        def _scatter(idx: torch.Tensor, sub: Dict[str, torch.Tensor], route_id: int) -> None:
            out_verts[idx] = sub["verts"].float()
            out_j21[idx] = sub["joints21"].float()
            out_pres[idx] = sub["pres_logit"].float()
            out_r6[idx] = sub["rot6d"].float()
            out_rm[idx] = sub["rotmats"].float()
            out_bt[idx] = sub["betas"].float()
            out_tc[idx] = sub["t_cam"].float()
            out_ge[idx] = sub["g_eff"].float()
            out_hb[idx] = sub["hand_blend"].float()
            out_sv[idx] = sub["surf_valid"].float()
            out_zm[idx] = sub["z_mono"].float()
            out_zr[idx] = sub["z_rgbd"].float()
            out_route[idx] = route_id

        if is_stereo.any():
            idx = torch.where(is_stereo)[0]
            il_s = torch.nan_to_num(left_01[idx], nan=0.0, posinf=0.0, neginf=0.0)
            ir_s = torch.nan_to_num(right_01[idx], nan=0.0, posinf=0.0, neginf=0.0)
            g9, Z_m, mv = None, None, None
            if stereo_frontend is not None:
                sub_fi = None if eff_indices is None else [eff_indices[int(i)] for i in idx.tolist()]
                fe_out = self._call_frontend_with_indices(
                    stereo_frontend, il_s, ir_s, K_l[idx], K_r[idx], T_r2l[idx], frame_indices=sub_fi
                )
                g9 = fe_out.get("geom9")
                Z_m = fe_out.get("Z_map")
                mv = fe_out.get("m_valid")
            il_n, ir_n = self._norm(il_s), self._norm(ir_s)
            dtok = self._extract_dino(il_n)
            sub = self.head.forward_single_cam(
                dino_tok=dtok,
                img_l_norm=il_n,
                img_r_norm=ir_n,
                K_l=K_l[idx],
                K_r=K_r[idx],
                T_r2l=T_r2l[idx],
                geom9=g9,
                Z_map=Z_m,
                m_valid=mv,
                img_cam_01=il_s,
                has_left=torch.ones(len(idx), dtype=torch.bool, device=device),
                has_right=torch.ones(len(idx), dtype=torch.bool, device=device),
                has_stereo=torch.ones(len(idx), dtype=torch.bool, device=device),
            )
            _scatter(idx, sub, 0)

        if is_mono_l.any():
            idx = torch.where(is_mono_l)[0]
            il_m = torch.nan_to_num(left_01[idx], nan=0.0, posinf=0.0, neginf=0.0)
            il_n = self._norm(il_m)
            dtok = self._extract_dino(il_n)
            use_mono_d = is_mono_depth and (stereo_frontend is not None)
            if use_mono_d:
                sub_fi = None if eff_indices is None else [eff_indices[int(i)] for i in idx.tolist()]
                fe_m = self._call_frontend_with_indices(
                    stereo_frontend, il_m, None, K_l[idx], None, None, frame_indices=sub_fi
                )
                g9_m = fe_m.get("geom9")
                z_m = fe_m.get("Z_map")
                mv_m = fe_m.get("m_valid")
            else:
                g9_m = None
                z_m = None
                mv_m = None
            prev_mdo = self.head.mono_depth_override
            if use_mono_d:
                self.head.mono_depth_override = True
            try:
                sub = self.head.forward_single_cam(
                    dino_tok=dtok,
                    img_l_norm=il_n,
                    img_r_norm=None,
                    K_l=K_l[idx],
                    K_r=None,
                    T_r2l=None,
                    geom9=g9_m,
                    Z_map=z_m,
                    m_valid=mv_m,
                    img_cam_01=il_m,
                    has_left=torch.ones(len(idx), dtype=torch.bool, device=device),
                    has_right=torch.zeros(len(idx), dtype=torch.bool, device=device),
                    has_stereo=torch.zeros(len(idx), dtype=torch.bool, device=device),
                )
            finally:
                self.head.mono_depth_override = prev_mdo
            _scatter(idx, sub, 1)

        if is_mono_r.any():
            idx = torch.where(is_mono_r)[0]
            ir_m = torch.nan_to_num(right_01[idx], nan=0.0, posinf=0.0, neginf=0.0)
            ir_n = self._norm(ir_m)
            dtok = self._extract_dino(ir_n)
            sub_r = self.head.forward_single_cam(
                dino_tok=dtok,
                img_l_norm=ir_n,
                img_r_norm=None,
                K_l=K_r[idx],
                K_r=None,
                T_r2l=None,
                geom9=None,
                Z_map=None,
                m_valid=None,
                img_cam_01=ir_m,
                has_left=torch.ones(len(idx), dtype=torch.bool, device=device),
                has_right=torch.zeros(len(idx), dtype=torch.bool, device=device),
                has_stereo=torch.zeros(len(idx), dtype=torch.bool, device=device),
            )
            Tr = T_r2l[idx].float()
            Rr = Tr[:, :3, :3]
            sub_r["verts"] = transform_points(sub_r["verts"].float(), Tr)
            sub_r["joints21"] = transform_points(sub_r["joints21"].float(), Tr)
            sub_r["t_cam"] = transform_points(sub_r["t_cam"].float(), Tr)
            rm = sub_r["rotmats"].float().clone()
            rm[:, :, 0] = torch.einsum("nij,nsjk->nsik", Rr, rm[:, :, 0])
            sub_r["rotmats"] = rm
            r6 = sub_r["rot6d"].float().clone()
            r6[:, :, 0] = rotmat_to_rot6d(rm[:, :, 0])
            sub_r["rot6d"] = r6
            _scatter(idx, sub_r, 2)

        return {
            "verts": out_verts,
            "joints21": out_j21,
            "pres_logit": out_pres,
            "rot6d": out_r6,
            "rotmats": out_rm,
            "betas": out_bt,
            "t_cam": out_tc,
            "g_eff": out_ge,
            "hand_blend": out_hb,
            "surf_valid": out_sv,
            "z_mono": out_zm,
            "z_rgbd": out_zr,
            "route_id": out_route,
        }


def build_share_from_config(
    cfg: dict,
    mano_dir: str | Path,
    dino_extractor: Optional[nn.Module] = None,
    quality_gate: Optional[ImageQualityGate] = None,
) -> SHaReSystem:
    """Instantiate a `SHaReSystem` from a YAML/dict configuration."""
    mano_dir = Path(mano_dir)
    img_hw = (int(cfg.get("img_h", 384)), int(cfg.get("img_w", 512)))
    grid_hw = (int(cfg.get("grid_h", 24)), int(cfg.get("grid_w", 32)))
    head = SHaReHandHead(
        mano_left_path=mano_dir / "MANO_LEFT.pkl",
        mano_right_path=mano_dir / "MANO_RIGHT.pkl",
        d_model=int(cfg.get("d_model", 512)),
        n_layers=int(cfg.get("n_layers", 6)),
        n_heads=int(cfg.get("n_heads", 8)),
        dino_dim=int(cfg.get("dino_dim", 1024)),
        img_hw=img_hw,
        grid_hw=grid_hw,
        use_surface_sampler=bool(cfg.get("use_surface_sampler", True)),
        use_right_surface_feat=bool(cfg.get("use_right_surface_feat", True)),
        mono_depth_override=bool(cfg.get("mono_depth_override", False)),
        fpn_ch=int(cfg.get("fpn_ch", 64)),
        n_surface_verts=int(cfg.get("n_surface_verts", 64)),
        surface_refine_steps=int(cfg.get("surface_refine_steps", 2)),
        detach_ref_pts=bool(cfg.get("detach_ref_pts", False)),
        use_point_first=bool(cfg.get("use_point_first", True)),
        use_kabsch_orient=bool(cfg.get("use_kabsch_orient", True)),
        kabsch_detach=bool(cfg.get("kabsch_detach", True)),
        kabsch_blend_residual=bool(cfg.get("kabsch_blend_residual", True)),
        prune_kabsch=bool(cfg.get("prune_kabsch", True)),
        detach_pf_root=bool(cfg.get("detach_pf_root", True)),
        use_causal_pose_smoother=bool(cfg.get("use_causal_pose_smoother", True)),
        smoother_max_alpha=float(cfg.get("smoother_max_alpha", 0.70)),
        smoother_max_dt_s=float(cfg.get("smoother_max_dt_s", 0.08)),
        use_depth_conf_head=bool(cfg.get("use_depth_conf_head", True)),
        depth_conf_soft_floor=float(cfg.get("depth_conf_soft_floor", -4.6)),
        use_aux_joints=bool(cfg.get("use_aux_joints", True)),
        use_go_eye6=bool(cfg.get("use_go_eye6", True)),
        dropout=float(cfg.get("dropout", 0.05)),
    )
    return SHaReSystem(dino_extractor=dino_extractor, head=head, quality_gate=quality_gate)
