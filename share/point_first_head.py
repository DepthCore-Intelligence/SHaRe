"""Point-First uncertainty and residual MANO orientation/translation head."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from share.mano_layer import (
    DualHandMANO,
    MANO15_TO_OPENPOSE_IDX,
    fast_dual_mano_forward,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
)


class PointFirstUncertaintyHead(nn.Module):
    """Predicts per-joint Laplace uncertainties alongside residual SO(3) orientation and bounded translation."""

    def __init__(
        self,
        mano: DualHandMANO,
        d_model: int = 512,
        use_kabsch_orient: bool = True,
        kabsch_blend_residual: bool = True,
        prune_kabsch: bool = True,
        detach_pf_root: bool = True,
        pt_nll_soft_floor: float = -5.3,
        **_ignored: object,
    ):
        super().__init__()
        if use_kabsch_orient and not prune_kabsch:
            raise ValueError("Released SHaRe weights use the direct residual orientation path (prune_kabsch=True).")
        self.mano = mano
        self._parents_l = tuple(int(p) for p in mano.left.parents.tolist())
        self._parents_r = tuple(int(p) for p in mano.right.parents.tolist())
        self.d_model = int(d_model)
        self.use_kabsch_orient = bool(use_kabsch_orient)
        self.kabsch_blend_residual = bool(kabsch_blend_residual)
        self.prune_kabsch = bool(prune_kabsch)
        self.detach_pf_root = bool(detach_pf_root)
        self.pt_nll_soft_floor = float(pt_nll_soft_floor)

        self.register_buffer("eye6", DualHandMANO.identity_rot6d().view(1, 1, 1, 6), persistent=False)
        self.register_buffer("mano15_op_idx", torch.tensor(MANO15_TO_OPENPOSE_IDX, dtype=torch.long), persistent=False)

        # Auxiliary wrist-relative 3D joint head and per-joint Laplace uncertainty head.
        self.point_offset_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.point_log_sigma_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        if self.kabsch_blend_residual:
            nn.init.zeros_(self.point_offset_head[-1].weight)
        else:
            nn.init.normal_(self.point_offset_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.point_offset_head[-1].bias)
        nn.init.normal_(self.point_log_sigma_head[-1].weight, std=1e-3)
        nn.init.constant_(self.point_log_sigma_head[-1].bias, -4.0)

        # Residual global orientation and bounded metric translation heads.
        if self.use_kabsch_orient:
            self.kabsch_res_rot = nn.Sequential(
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 6),
            )
            self.kabsch_res_trans = nn.Sequential(
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 3),
            )
            nn.init.zeros_(self.kabsch_res_rot[-1].weight)
            nn.init.zeros_(self.kabsch_res_rot[-1].bias)
            nn.init.zeros_(self.kabsch_res_trans[-1].weight)
            nn.init.zeros_(self.kabsch_res_trans[-1].bias)
        else:
            self.kabsch_res_rot = None
            self.kabsch_res_trans = None

    def forward(
        self,
        hand_tok: torch.Tensor,
        joint_tok: torch.Tensor,
        t_cam_init: torch.Tensor,
        go_6d_fallback: torch.Tensor,
        fp_6d: torch.Tensor,
        betas_raw: torch.Tensor,
        pres_logit: torch.Tensor,
        j_anchor_rr: Optional[torch.Tensor] = None,
        skip_mano: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del pres_logit
        B = hand_tok.shape[0]
        hand_exp = hand_tok.unsqueeze(2).expand(-1, -1, 21, -1)
        j_ctx = torch.cat((joint_tok, hand_exp), dim=-1)
        hand_ctx = torch.cat((hand_tok, joint_tok.mean(dim=2)), dim=-1)

        # Per-joint heteroscedastic Laplace uncertainties (aggregated by temporal refinement)
        ls_raw = self.point_log_sigma_head(j_ctx).squeeze(-1).float()
        lo = self.pt_nll_soft_floor
        log_sigma_j = (lo + F.softplus(ls_raw - lo)).clamp_max(0.0)

        betas = betas_raw.float().clamp(-4.0, 4.0)

        # Direct residual SO(3) orientation and bounded (+/-50 mm) wrist translation update
        if self.use_kabsch_orient:
            dR = rot6d_to_rotmat(
                self.eye6.squeeze(2).expand(B, 2, 6).float() + self.kabsch_res_rot(hand_ctx).float()
            )
            R_glob = rot6d_to_rotmat(go_6d_fallback.float()) @ dR
            go_6d = rotmat_to_rot6d(R_glob)
            dt_res = 0.05 * torch.tanh(self.kabsch_res_trans(hand_ctx).float())
            t_cam = t_cam_init.float() + dt_res
            t_cam = torch.cat((t_cam[..., :2], t_cam[..., 2:].clamp_min(0.05)), dim=-1)
        else:
            go_6d = go_6d_fallback.float()
            t_cam = t_cam_init.float()

        rot6d = torch.cat((go_6d.unsqueeze(2), fp_6d.float()), dim=2)
        out: Dict[str, torch.Tensor] = {
            "rot6d": rot6d,
            "betas": betas,
            "betas_raw": betas_raw.float(),
            "t_cam": t_cam,
            "log_sigma_j": log_sigma_j,
        }
        if j_anchor_rr is not None:
            pt_rr = j_anchor_rr.float() + self.point_offset_head(j_ctx).float()
            t_pf_root = t_cam_init.detach().float() if self.detach_pf_root else t_cam_init.float()
            j_pt = t_pf_root.unsqueeze(2) + pt_rr
            out["joints21_pt"] = torch.cat((j_pt[..., :2], j_pt[..., 2:].clamp_min(0.04)), dim=-1)

        if skip_mano:
            out["rotmats"] = rot6d_to_rotmat(rot6d)
            return out

        mano_out = fast_dual_mano_forward(
            self.mano, self._parents_l, self._parents_r, rot6d, betas, t_cam, wrist_centered=True
        )
        out.update(
            {
                "verts": mano_out["verts"],
                "joints21": mano_out["joints21"],
                "rotmats": mano_out["rotmats"],
                "mano_cam_trans": mano_out["mano_cam_trans"],
            }
        )
        return out
