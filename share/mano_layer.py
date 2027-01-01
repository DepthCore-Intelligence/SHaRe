"""Pure-PyTorch, chumpy-free, scipy-free differentiable MANO v1.2 layer (Left & Right).

Loads official `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` directly (obtained separately from MPI-IS at
https://mano.is.tue.mpg.de/), applies the `MANO_LEFT` shapedirs X-sign mirror fix, and outputs
778 camera-frame vertices plus 21 OpenPose-ordered metric 3D joints.

All MANO template buffers are registered with `persistent=False` so MPI MANO geometry is never
serialized into SHaRe checkpoints.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Canonical MANO 5 fingertip vertex IDs (thumb, index, middle, ring, pinky)
MANO_TIP_VERTEX_IDS = (744, 320, 443, 554, 671)

# Remap MANO 16 joints + 5 fingertip vertices -> 21 OpenPose joints:
# 0: wrist, 1-4: thumb, 5-8: index, 9-12: middle, 13-16: ring, 17-20: pinky
MANO_TO_OPENPOSE_21 = (
    0,
    13, 14, 15, 16,
    1, 2, 3, 17,
    4, 5, 6, 18,
    10, 11, 12, 19,
    7, 8, 9, 20,
)

# OpenPose 21-joint -> MANO 15 articulated finger joint index mapping
MANO15_TO_OPENPOSE_IDX = (5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3)

OPENPOSE_HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


class _ScipyCscStub:
    """Pure-NumPy CSC sparse matrix stub so MANO `J_regressor` loads without scipy."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    def toarray(self) -> np.ndarray:
        rows, cols = self._shape
        data = np.asarray(self.data)
        indices = np.asarray(self.indices, dtype=np.int64)
        indptr = np.asarray(self.indptr, dtype=np.int64)
        out = np.zeros((rows, cols), dtype=data.dtype)
        for c in range(cols):
            lo, hi = int(indptr[c]), int(indptr[c + 1])
            if hi > lo:
                out[indices[lo:hi], c] = data[lo:hi]
        return out


class _ChumpyStub:
    """Minimal stub to unpickle chumpy arrays without installing chumpy."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _ChumpyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("scipy.sparse") and "csc" in name:
            return _ScipyCscStub
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def _unwrap_chumpy(obj):
    if isinstance(obj, _ScipyCscStub):
        return obj.toarray()
    if isinstance(obj, _ChumpyStub):
        d = obj.__dict__
        if "idxs" in d and "a" in d:
            base = np.asarray(_unwrap_chumpy(d["a"]))
            arr = base.ravel()[np.asarray(d["idxs"], dtype=np.int64)]
            if d.get("preferred_shape") is not None:
                arr = arr.reshape(d["preferred_shape"])
            return arr
        for key in ("x", "r", "a", "_x"):
            if key in d:
                return _unwrap_chumpy(d[key])
        raise ValueError(f"Unexpected chumpy stub fields: {list(d.keys())}")
    if hasattr(obj, "toarray"):
        return obj.toarray()
    return obj


def load_mano_pkl(pkl_path: str | Path) -> Dict[str, np.ndarray]:
    """Load official `MANO_LEFT.pkl` or `MANO_RIGHT.pkl` without chumpy or scipy."""
    p = Path(pkl_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"MANO model file not found: {p}\n"
            "SHaRe does not bundle MPI MANO files. Register and download MANO_LEFT.pkl and "
            "MANO_RIGHT.pkl from https://mano.is.tue.mpg.de/ and place them under --mano-dir."
        )
    with open(p, "rb") as f:
        raw = _ChumpyUnpickler(f, encoding="latin1").load()
    return {k: _unwrap_chumpy(v) for k, v in raw.items()}


@torch.amp.autocast("cuda", enabled=False)
def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Differentiable 6D rotation representation (Zhou et al.) -> 3x3 rotation matrix."""
    orig_shape = x.shape[:-1]
    xf = x.float().reshape(-1, 2, 3)
    a1 = xf[:, 0]
    a2 = xf[:, 1]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-8)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    rot = torch.stack((b1, b2, b3), dim=-1)
    return rot.reshape(*orig_shape, 3, 3)


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """`(..., 3, 3)` rotation matrix -> `(..., 6)` storing the first two columns `[c1, c2]`."""
    orig_shape = R.shape[:-2]
    c1 = R[..., :, 0]
    c2 = R[..., :, 1]
    return torch.cat((c1, c2), dim=-1).reshape(*orig_shape, 6)


@torch.amp.autocast("cuda", enabled=False)
def axis_angle_to_rotmat(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: `(..., 3)` axis-angle -> `(..., 3, 3)` rotation matrix."""
    orig_shape = aa.shape[:-1]
    v = aa.float().reshape(-1, 3)
    angle = torch.linalg.norm(v, dim=-1, keepdim=True)
    small = angle < 1e-6
    safe_angle = torch.where(small, torch.ones_like(angle), angle)
    axis = v / safe_angle
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = torch.zeros_like(kx)
    K = torch.stack(
        (
            torch.stack((zero, -kz, ky), dim=-1),
            torch.stack((kz, zero, -kx), dim=-1),
            torch.stack((-ky, kx, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=v.device, dtype=torch.float32).unsqueeze(0)
    sin_a = torch.sin(angle).unsqueeze(-1)
    cos_a = torch.cos(angle).unsqueeze(-1)
    R_rodrigues = eye + sin_a * K + (1.0 - cos_a) * (K @ K)
    kx_raw, ky_raw, kz_raw = v[:, 0], v[:, 1], v[:, 2]
    K_raw = torch.stack(
        (
            torch.stack((zero, -kz_raw, ky_raw), dim=-1),
            torch.stack((kz_raw, zero, -kx_raw), dim=-1),
            torch.stack((-ky_raw, kx_raw, zero), dim=-1),
        ),
        dim=-2,
    )
    R_small = eye + K_raw + 0.5 * (K_raw @ K_raw)
    R = torch.where(small.unsqueeze(-1), R_small, R_rodrigues)
    return R.reshape(*orig_shape, 3, 3)


@torch.amp.autocast("cuda", enabled=False)
def rotmat_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Numerically stable SO(3) logarithm: `(..., 3, 3)` rotation matrix -> `(..., 3)` axis-angle.

    Handles both small angles (`theta -> 0`) and exact 180-degree rotations (`theta -> pi`).
    """
    orig_shape = R.shape[:-2]
    Rf = R.float().reshape(-1, 3, 3)
    v = torch.stack(
        (
            Rf[:, 2, 1] - Rf[:, 1, 2],
            Rf[:, 0, 2] - Rf[:, 2, 0],
            Rf[:, 1, 0] - Rf[:, 0, 1],
        ),
        dim=-1,
    )
    v_norm = torch.linalg.norm(v, dim=-1)
    trace = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    cos_a = 0.5 * (trace - 1.0)
    sin_a = 0.5 * v_norm
    angle = torch.atan2(sin_a, cos_a)

    # General branch: v / (2 sin(theta)) * theta = (angle / v_norm) * v
    aa_general = v * (angle / v_norm.clamp_min(1e-8)).unsqueeze(-1)
    # Near-zero branch: theta / (2 sin(theta)) ~ 0.5
    aa_small = 0.5 * v
    # Near-pi branch: exact symmetric projection 0.5 * (R + R^T) - cos(theta) * I = (1 - cos(theta)) u u^T
    eye3 = torch.eye(3, device=Rf.device, dtype=Rf.dtype).unsqueeze(0)
    M = 0.5 * (Rf + Rf.transpose(-1, -2)) - cos_a.view(-1, 1, 1) * eye3
    diag = torch.stack((M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]), dim=-1)
    best_idx = diag.argmax(dim=-1)
    col = M[torch.arange(Rf.shape[0], device=Rf.device), :, best_idx]
    axis_pi = col / torch.linalg.norm(col, dim=-1, keepdim=True).clamp_min(1e-8)
    # Align sign with v when v is non-degenerate
    dot_v = (axis_pi * v).sum(dim=-1, keepdim=True)
    sign_v = torch.where(dot_v < -1e-7, -torch.ones_like(dot_v), torch.ones_like(dot_v))
    aa_pi = axis_pi * sign_v * angle.unsqueeze(-1)

    is_small = (angle < 1e-3).unsqueeze(-1)
    is_pi = ((cos_a < -0.999) & (sin_a < 0.05)).unsqueeze(-1)
    aa = torch.where(is_small, aa_small, torch.where(is_pi, aa_pi, aa_general))
    return aa.reshape(*orig_shape, 3)


class MANOLayer(nn.Module):
    """Differentiable single-hand MANO v1.2 layer (flat-hand rest pose, non-persistent buffers)."""

    def __init__(self, pkl_path: str | Path, is_right: bool, num_betas: int = 10):
        super().__init__()
        self.is_right = bool(is_right)
        self.num_betas = int(num_betas)
        data = load_mano_pkl(pkl_path)

        v_template = np.asarray(data["v_template"], dtype=np.float32)
        shapedirs = np.asarray(data["shapedirs"], dtype=np.float32)[:, :, :num_betas].copy()
        if not self.is_right:
            # Official MANO_LEFT.pkl has an un-negated X axis in shapedirs.
            shapedirs[:, 0, :] *= -1.0

        posedirs = np.asarray(data["posedirs"], dtype=np.float32)
        J_regressor = np.asarray(data["J_regressor"], dtype=np.float32)
        weights = np.asarray(data["weights"], dtype=np.float32)
        faces = np.asarray(data["f"], dtype=np.int64)
        parents = np.asarray(data["kintree_table"][0], dtype=np.int64).copy()
        parents[0] = -1
        hands_mean = np.asarray(data["hands_mean"], dtype=np.float32)

        self.register_buffer("v_template", torch.from_numpy(v_template), persistent=False)
        self.register_buffer("shapedirs", torch.from_numpy(shapedirs), persistent=False)
        self.register_buffer("posedirs", torch.from_numpy(posedirs.reshape(-1, 135)), persistent=False)
        self.register_buffer("J_regressor", torch.from_numpy(J_regressor), persistent=False)
        self.register_buffer("weights", torch.from_numpy(weights), persistent=False)
        self.register_buffer("faces", torch.from_numpy(faces), persistent=False)
        self.register_buffer("parents", torch.from_numpy(parents), persistent=False)
        self.register_buffer("hands_mean", torch.from_numpy(hands_mean), persistent=False)
        self.register_buffer("tip_ids", torch.tensor(MANO_TIP_VERTEX_IDS, dtype=torch.long), persistent=False)
        self.register_buffer("joint_map", torch.tensor(MANO_TO_OPENPOSE_21, dtype=torch.long), persistent=False)
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32), persistent=False)
        self._parents_tuple = tuple(int(p) for p in parents.tolist())

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        rotmats: torch.Tensor,
        betas: torch.Tensor,
        wrist_trans: Optional[torch.Tensor] = None,
        wrist_centered: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return fast_mano_single_forward(self, self._parents_tuple, rotmats, betas, wrist_trans, wrist_centered)


@torch.amp.autocast("cuda", enabled=False)
def fast_mano_single_forward(
    layer: MANOLayer,
    parents_tuple: Tuple[int, ...],
    rotmats: torch.Tensor,
    betas: torch.Tensor,
    wrist_trans: Optional[torch.Tensor] = None,
    wrist_centered: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sync-free differentiable MANO v1.2 forward kinematics.

    Follows the canonical SMPL/MANO convention matching `manopth`/`smplx` and SHaRe checkpoints:
    when `wrist_centered=True`, applies `mano_cam_trans = wrist_trans - J_rest[:, 0]` (rest-pose
    root offset) and regresses the 16 skeletal joints from the posed LBS mesh via `J_regressor @ verts`,
    concatenated with the 5 fingertip vertices mapped into OpenPose21 order.
    """
    rm = rotmats.float()
    bt = betas.float()
    B = rm.shape[0]
    if rm.shape != (B, 16, 3, 3):
        raise ValueError(f"Expected rotmats (B, 16, 3, 3), got {tuple(rm.shape)}")
    if bt.shape != (B, layer.num_betas):
        raise ValueError(f"Expected betas (B, {layer.num_betas}), got {tuple(bt.shape)}")

    v_shaped = layer.v_template.unsqueeze(0) + torch.einsum("vck,bk->bvc", layer.shapedirs, bt)
    J_rest = torch.einsum("jv,bvc->bjc", layer.J_regressor, v_shaped)
    pose_feat = (rm[:, 1:] - layer.eye3.view(1, 1, 3, 3)).reshape(B, 135)
    v_posed = v_shaped + (pose_feat @ layer.posedirs.t()).reshape(B, 778, 3)

    rel_joints = J_rest.clone()
    rel_joints[:, 1:] = J_rest[:, 1:] - J_rest[:, layer.parents[1:]]

    glob_R = [rm[:, 0]]
    glob_t = [rel_joints[:, 0]]
    for i in range(1, 16):
        p = parents_tuple[i]
        Rp = glob_R[p]
        glob_R.append(Rp @ rm[:, i])
        glob_t.append(glob_t[p] + torch.einsum("bij,bj->bi", Rp, rel_joints[:, i]))

    G_R = torch.stack(glob_R, dim=1)
    G_t = torch.stack(glob_t, dim=1)
    T_t = G_t - torch.einsum("bjik,bjk->bji", G_R, J_rest)

    W_R = torch.einsum("vj,bjik->bvik", layer.weights, G_R)
    W_t = torch.einsum("vj,bji->bvi", layer.weights, T_t)
    verts_lbs = torch.einsum("bvik,bvk->bvi", W_R, v_posed) + W_t

    root_offset = J_rest[:, 0]
    if wrist_trans is not None:
        t_in = wrist_trans.float()
        mano_cam_trans = (t_in - root_offset) if wrist_centered else t_in
    else:
        mano_cam_trans = -root_offset if wrist_centered else torch.zeros_like(root_offset)
    verts = verts_lbs + mano_cam_trans.unsqueeze(1)
    joints_16 = torch.einsum("jv,bvc->bjc", layer.J_regressor, verts)
    tips = verts[:, layer.tip_ids, :]
    joints_21 = torch.cat((joints_16, tips), dim=1)[:, layer.joint_map, :]
    return verts, joints_21, mano_cam_trans


class DualHandMANO(nn.Module):
    """Unified Left (slot 0) + Right (slot 1) differentiable MANO v1.2 module."""

    def __init__(self, left_pkl: str | Path, right_pkl: str | Path, num_betas: int = 10):
        super().__init__()
        self.left = MANOLayer(left_pkl, is_right=False, num_betas=num_betas)
        self.right = MANOLayer(right_pkl, is_right=True, num_betas=num_betas)

    def forward(
        self,
        rot6d: torch.Tensor,
        betas: torch.Tensor,
        t_cam: torch.Tensor,
        wrist_centered: bool = True,
    ) -> Dict[str, torch.Tensor]:
        return fast_dual_mano_forward(
            self,
            self.left._parents_tuple,
            self.right._parents_tuple,
            rot6d,
            betas,
            t_cam,
            wrist_centered=wrist_centered,
        )

    @staticmethod
    def identity_rot6d(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=dtype)


@torch.amp.autocast("cuda", enabled=False)
def fast_dual_mano_forward(
    dual_mano: DualHandMANO,
    parents_l: Tuple[int, ...],
    parents_r: Tuple[int, ...],
    rot6d: torch.Tensor,
    betas: torch.Tensor,
    t_cam: torch.Tensor,
    wrist_centered: bool = True,
) -> Dict[str, torch.Tensor]:
    """Sync-free `DualHandMANO` forward kinematics returning 778v meshes + 21 OpenPose joints."""
    rotmats = rot6d_to_rotmat(rot6d)
    vl, jl, ctl = fast_mano_single_forward(
        dual_mano.left, parents_l, rotmats[:, 0], betas[:, 0], t_cam[:, 0], wrist_centered
    )
    vr, jr, ctr = fast_mano_single_forward(
        dual_mano.right, parents_r, rotmats[:, 1], betas[:, 1], t_cam[:, 1], wrist_centered
    )
    return {
        "verts": torch.stack((vl, vr), dim=1),
        "joints21": torch.stack((jl, jr), dim=1),
        "rotmats": rotmats,
        "mano_cam_trans": torch.stack((ctl, ctr), dim=1),
    }
