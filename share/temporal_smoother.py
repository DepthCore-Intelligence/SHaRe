"""Lightweight 0.14M causal pose-space temporal refiner and O(1) streaming state.

Guarantees exact `0.0` identity on single frames (`state is None`), sparse frame gaps
(`dt <= 0` or `dt > max_dt_s`), and re-entering hands whose previous frame had `pres_logit < 0`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from share.geometry import transform_points
from share.mano_layer import DualHandMANO, rot6d_to_rotmat, rotmat_to_rot6d


@dataclass
class TemporalState:
    """O(1) causal streaming state carried from frame `t-1` to frame `t` in left-camera coordinates."""

    t_cam: torch.Tensor                  # (B, 2, 3) wrist translations (m)
    rotmats_g: torch.Tensor              # (B, 2, 3, 3) global hand orientations
    pres_logit: torch.Tensor             # (B, 2) previous hand presence logits
    ts_s: torch.Tensor                   # (B,) timestamp in seconds
    valid: torch.Tensor                  # (B,) bool valid previous-frame mask
    vel_t: Optional[torch.Tensor] = None # (B, 2, 3) causal wrist velocity (m/s)
    fp_6d: Optional[torch.Tensor] = None # (B, 2, 15, 6) previous finger pose 6D rotations


@torch.amp.autocast("cuda", enabled=False)
def transform_temporal_state(state: TemporalState, T_src2dst: torch.Tensor) -> TemporalState:
    """Rigidly transform 3D pose anchors in `TemporalState` by SE(3) `T_src2dst` `(B, 4, 4)`."""
    R = T_src2dst[:, :3, :3].float()
    return TemporalState(
        t_cam=transform_points(state.t_cam.float(), T_src2dst),
        rotmats_g=torch.einsum("bij,bsjk->bsik", R, state.rotmats_g.float()),
        pres_logit=state.pres_logit,
        ts_s=state.ts_s,
        valid=state.valid,
        vel_t=None if state.vel_t is None else torch.einsum("bij,bsj->bsi", R, state.vel_t.float()),
        fp_6d=state.fp_6d,
    )


class CausalPoseResidualSmoother(nn.Module):
    """0.14M-parameter causal pose-space refiner over wrist translation and SO(3) hand rotations."""

    def __init__(self, d_model: int = 512, max_alpha: float = 0.70, max_dt_s: float = 0.08):
        super().__init__()
        self.d_model = int(d_model)
        self.max_alpha = float(max_alpha)
        self.max_dt_s = float(max_dt_s)
        # Per-hand features: hand_ctx(2*d_model) + delta_t(3) + cv_delta_t(3) + rot_rel_res(6)
        #   + mean_abs_dfp(1) + dt_s(1) + pres_prev(1) + pres_curr(1) + mean_log_sigma(1)
        in_dim = d_model * 2 + 17
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 3 + 15),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("eye6", DualHandMANO.identity_rot6d().view(1, 1, 6), persistent=False)

    def _safe_rot6d_to_rotmat(self, x: torch.Tensor) -> torch.Tensor:
        """Project 6D rotation residuals to SO(3), falling back to identity if columns degenerate."""
        first, second = x.float().reshape(*x.shape[:-1], 2, 3).unbind(-2)
        first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
        unit_first = first / first_norm.clamp_min(1e-8)
        second_res = second - (second * unit_first).sum(-1, keepdim=True) * unit_first
        second_norm = torch.linalg.vector_norm(second_res, dim=-1, keepdim=True)
        usable = torch.isfinite(x).all(-1, keepdim=True) & (first_norm > 1e-4) & (second_norm > 1e-4)
        identity6 = self.eye6.reshape(6).to(x)
        return rot6d_to_rotmat(torch.where(usable, x, identity6))

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        t_curr: torch.Tensor,
        rotmats_curr: torch.Tensor,
        rot6d_curr: torch.Tensor,
        hand_ctx: torch.Tensor,
        pres_logit_curr: torch.Tensor,
        state: Optional[TemporalState],
        dT_prev2curr: Optional[torch.Tensor] = None,
        ts_curr_s: Optional[torch.Tensor] = None,
        log_sigma_j: Optional[torch.Tensor] = None,
        return_any_bool: bool = True,
    ):
        if state is None:
            if return_any_bool:
                return t_curr.float(), rot6d_curr.float(), False
            return (
                t_curr.float(),
                rot6d_curr.float(),
                torch.zeros((t_curr.shape[0], t_curr.shape[1]), device=t_curr.device, dtype=torch.bool),
            )

        B = t_curr.shape[0]
        device = t_curr.device
        if dT_prev2curr is not None:
            st_t = transform_temporal_state(state, dT_prev2curr.float())
        else:
            st_t = state

        if ts_curr_s is None:
            dt_s_f64 = torch.full((B,), 1.0 / 30.0, device=device, dtype=torch.float64)
        else:
            dt_s_f64 = (ts_curr_s.to(dtype=torch.float64) - state.ts_s.to(dtype=torch.float64)).clamp(0.0, 1.0)

        prev_hand_vis = state.pres_logit.detach().float() >= 0.0
        # 1 ns tolerance prevents float64 ULP jitter from disabling smoothing at exact boundary rates (e.g. 12.5 FPS).
        active_row = state.valid.bool() & (dt_s_f64 > 0.0) & (dt_s_f64 <= float(self.max_dt_s) + 1e-9)
        dt_s = dt_s_f64.float()
        active_hand = active_row.unsqueeze(1) & prev_hand_vis
        ah_1 = active_hand.unsqueeze(-1)

        tc = t_curr.float()
        rm = rotmats_curr.float()
        r6 = rot6d_curr.float()
        R_g_c = rm[:, :, 0]
        R_g_p = st_t.rotmats_g.float()
        R_rel = torch.einsum("bsji,bsjk->bsik", R_g_c, R_g_p)
        eye6 = self.eye6.float()
        r_rel_res = torch.where(
            ah_1,
            rotmat_to_rot6d(R_rel) - eye6,
            torch.zeros((B, 2, 6), device=device, dtype=torch.float32),
        )

        dt_prev = torch.where(ah_1, (st_t.t_cam.float() - tc).clamp(-0.25, 0.25), torch.zeros_like(tc))
        if st_t.vel_t is not None:
            cv_pred = st_t.t_cam.float() + st_t.vel_t.float() * dt_s.view(B, 1, 1)
            dt_cv = torch.where(ah_1, (cv_pred - tc).clamp(-0.25, 0.25), torch.zeros_like(tc))
        else:
            dt_cv = dt_prev

        fp_c_6d = r6[:, :, 1:]
        if st_t.fp_6d is not None:
            dfp_abs = torch.where(
                ah_1,
                (st_t.fp_6d.float() - fp_c_6d).abs().mean(dim=(-1, -2), keepdim=False).unsqueeze(-1),
                torch.zeros((B, 2, 1), device=device, dtype=torch.float32),
            )
        else:
            dfp_abs = torch.zeros((B, 2, 1), device=device, dtype=torch.float32)

        pres_p = torch.sigmoid(st_t.pres_logit.float()).unsqueeze(-1)
        pres_c = torch.sigmoid(pres_logit_curr.float()).unsqueeze(-1)
        mean_ls = (
            torch.zeros((B, 2, 1), device=device, dtype=torch.float32)
            if log_sigma_j is None
            else log_sigma_j.detach().float().mean(dim=-1, keepdim=True)
        )
        feat = torch.cat(
            (
                hand_ctx.float(),
                dt_prev,
                dt_cv,
                r_rel_res,
                dfp_abs,
                dt_s.view(B, 1, 1).expand(B, 2, 1),
                pres_p,
                pres_c,
                mean_ls,
            ),
            dim=-1,
        )
        raw = self.mlp(feat)
        alphas = self.max_alpha * torch.tanh(raw)
        alphas_m = alphas * active_hand.float().unsqueeze(-1)
        a_t = alphas_m[..., 0:1]
        a_cv = alphas_m[..., 1:2]
        a_r = alphas_m[..., 2:3]
        a_fp = alphas_m[..., 3:].unsqueeze(-1)

        t_out = tc + a_t * dt_prev + a_cv * (dt_cv - dt_prev)
        t_out = torch.cat((t_out[..., :2], t_out[..., 2:].clamp_min(0.05)), dim=-1)

        dR_g = self._safe_rot6d_to_rotmat(eye6 + a_r * r_rel_res)
        go_out = rotmat_to_rot6d(R_g_c @ dR_g)

        if st_t.fp_6d is not None:
            R_fp_c = rm[:, :, 1:]
            R_fp_p = rot6d_to_rotmat(st_t.fp_6d.float())
            R_fp_rel = torch.einsum("bsnji,bsnjk->bsnik", R_fp_c, R_fp_p)
            fp_rel_res = rotmat_to_rot6d(R_fp_rel) - eye6.unsqueeze(2)
            dR_fp = self._safe_rot6d_to_rotmat(eye6.unsqueeze(2) + a_fp * fp_rel_res)
            fp_out = rotmat_to_rot6d(R_fp_c @ dR_fp)
        else:
            fp_out = fp_c_6d

        t_out = torch.where(ah_1, t_out, tc)
        r6_cand = torch.cat((go_out.unsqueeze(2), fp_out), dim=2)
        r6_out = torch.where(active_hand.view(B, 2, 1, 1), r6_cand, r6)
        if return_any_bool:
            return t_out, r6_out, bool(active_hand.any().item())
        return t_out, r6_out, active_hand
