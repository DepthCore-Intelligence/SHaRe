"""CPU unit, regression, and release-hygiene test suite for SHaRe.

Runnable via either `pytest -v tests/test_share.py` or `python tests/test_share.py`.
"""
from __future__ import annotations

import pickle
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Synthetic MANO & DINOv3 Fixtures (CPU-fast, zero external downloads)
# ---------------------------------------------------------------------------

def _write_synthetic_mano_dir(target_dir: Path) -> Path:
    rng = np.random.default_rng(123)
    v_template = rng.normal(scale=0.04, size=(778, 3)).astype(np.float32)
    v_template[:, 2] += 0.02

    faces = np.zeros((1538, 3), dtype=np.int64)
    for i in range(1538):
        a = i % 776
        faces[i] = [a, a + 1, a + 2]

    J_regressor = np.zeros((16, 778), dtype=np.float32)
    for j in range(16):
        J_regressor[j, j * 40 : (j + 1) * 40] = 1.0 / 40.0

    weights = np.zeros((778, 16), dtype=np.float32)
    for v in range(778):
        # Assign wrist-regressor vertices (0..39) cleanly to root bone 0, mirroring official MANO.
        weights[v, 0 if v < 40 else (v % 16)] = 1.0

    kintree = np.array(
        [
            [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14],
            list(range(16)),
        ],
        dtype=np.int64,
    )

    shapedirs_r = rng.normal(scale=0.005, size=(778, 3, 10)).astype(np.float32)
    posedirs = rng.normal(scale=0.001, size=(778, 3, 135)).astype(np.float32)
    hands_mean = np.zeros((45,), dtype=np.float32)

    mano_r = {
        "v_template": v_template,
        "shapedirs": shapedirs_r,
        "posedirs": posedirs,
        "J_regressor": J_regressor,
        "weights": weights,
        "f": faces,
        "kintree_table": kintree,
        "hands_mean": hands_mean,
    }
    mano_l = dict(mano_r)
    v_l = v_template.copy()
    v_l[:, 0] *= -1.0
    mano_l["v_template"] = v_l
    mano_l["shapedirs"] = shapedirs_r.copy()

    target_dir.mkdir(parents=True, exist_ok=True)
    with open(target_dir / "MANO_LEFT.pkl", "wb") as f:
        pickle.dump(mano_l, f)
    with open(target_dir / "MANO_RIGHT.pkl", "wb") as f:
        pickle.dump(mano_r, f)
    return target_dir


class _DummyDINOv3ViT(nn.Module):
    """Lightweight CPU stand-in implementing DINOv3's `get_intermediate_layers` contract."""

    def __init__(self, grid_hw=(24, 32), dim: int = 1024):
        super().__init__()
        self.grid_hw = grid_hw
        self.dim = dim
        self.proj = nn.Conv2d(3, dim, kernel_size=16, stride=16)

    def get_intermediate_layers(self, x: torch.Tensor, n=(11, 17, 23), reshape: bool = False, norm: bool = True):
        del n, reshape, norm
        feat = self.proj(x).flatten(2).transpose(1, 2)
        return (feat * 0.5, feat * 0.8, feat)

    def forward_features(self, x: torch.Tensor):
        feat = self.proj(x).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": feat}


def _load_default_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "share.yaml").read_text())


def _load_sparse_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "share_sparse.yaml").read_text())


# ---------------------------------------------------------------------------
# 1. Clean Imports, Configs & Exact Weight Schema
# ---------------------------------------------------------------------------

def test_clean_imports_and_configs():
    import share
    from share import list_stereo_frontends

    assert share.__version__ == "1.0.0"
    dense_cfg = _load_default_cfg()
    sparse_cfg = _load_sparse_cfg()

    assert dense_cfg["model_name"] == "share"
    assert dense_cfg["stereo_backend"] == "stereovit"
    assert sparse_cfg["model_name"] == "share_sparse"
    assert sparse_cfg["stereo_backend"] == "none"
    assert dense_cfg["img_h"] == 384 and dense_cfg["img_w"] == 512
    assert dense_cfg["surface_refine_steps"] == 2
    assert dense_cfg["use_causal_pose_smoother"] is True

    expected_backends = {"stereovit", "stereovit_gray", "fast_foundationstereo", "s2m2", "depthpro2_mono", "precomputed"}
    assert expected_backends.issubset(set(list_stereo_frontends()))


# ---------------------------------------------------------------------------
# 2. Geometry: Triangulation, Plucker PE, 9-Ch Metric Depth, NaN Guard & Rectification
# ---------------------------------------------------------------------------

def test_geometry_triangulation_nan_guard_and_rectification():
    from share.geometry import (
        build_9ch_metric_geom,
        build_9ch_metric_geom_from_depth,
        build_plucker_features,
        depth_to_disparity,
        disparity_to_depth,
        invert_se3,
        project_points,
        rectify_stereo_if_needed,
        transform_points,
        triangulate_stereo_points,
        unrectify_points_and_orient,
    )
    from share.model import PatchConvGeoEncoder

    B = 2
    K_l = torch.tensor([[[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]]] * B)
    K_r = torch.tensor([[[365.0, 0.0, 250.0], [0.0, 365.0, 195.0], [0.0, 0.0, 1.0]]] * B)
    R_np, _ = cv2.Rodrigues(np.array([0.05, -0.08, 0.03], dtype=np.float64))
    T_r2l = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    T_r2l[:, :3, :3] = torch.from_numpy(R_np.astype(np.float32))
    T_r2l[:, :3, 3] = torch.tensor([0.072, 0.005, -0.004])

    torch.manual_seed(7)
    pts_l_gt = torch.rand(B, 2, 21, 3) * 0.25 - 0.125
    pts_l_gt[..., 2] = torch.rand(B, 2, 21) * 0.6 + 0.35
    pts_r_gt = transform_points(pts_l_gt, invert_se3(T_r2l))
    uv_l = project_points(pts_l_gt, K_l)
    uv_r = project_points(pts_r_gt, K_r)

    pts_l_rec, ray_gap = triangulate_stereo_points(uv_l, uv_r, K_l, K_r, T_r2l)
    assert (pts_l_rec - pts_l_gt).abs().max().item() < 1e-4
    assert ray_gap.max().item() < 1e-4

    # Small-angle triangulation accuracy (10 mm baseline at 3.0 m depth must avoid float32 cancellation)
    K_sa = torch.tensor([[[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]]])
    T_sa = torch.eye(4).unsqueeze(0)
    T_sa[:, 0, 3] = 0.010
    p_far = torch.tensor([[[0.0, 0.0, 3.0]]])
    uv_l_far = project_points(p_far, K_sa)
    uv_r_far = project_points(transform_points(p_far, invert_se3(T_sa)), K_sa)
    p_far_rec, _ = triangulate_stereo_points(uv_l_far, uv_r_far, K_sa, K_sa, T_sa)
    assert (p_far_rec - p_far).abs().max().item() < 5e-4

    # Degenerate zero-baseline triangulation & zero effective disparity must flag invalid cleanly
    _, gap_zero_b = triangulate_stereo_points(uv_l_far, uv_r_far, K_sa, K_sa, torch.eye(4).unsqueeze(0))
    assert torch.isinf(gap_zero_b).all()
    z_zero_d = disparity_to_depth(torch.zeros((1, 8, 8)), K_sa, K_sa, T_sa)
    assert z_zero_d.abs().max().item() == 0.0

    # Disparity <-> depth round-trip
    depth_in = torch.full((B, 64, 64), 0.62, dtype=torch.float32)
    disp = depth_to_disparity(depth_in, K_l, K_r, T_r2l)
    depth_rt = disparity_to_depth(disp, K_l, K_r, T_r2l)
    assert (depth_rt - depth_in).abs().max().item() < 1e-5

    # Plucker ray PE
    pl_l = build_plucker_features(24, 32, 384, 512, K_l, torch.eye(4).unsqueeze(0).repeat(B, 1, 1))
    pl_r = build_plucker_features(24, 32, 384, 512, K_r, T_r2l)
    assert pl_l.shape == (B, 768, 29) and pl_r.shape == (B, 768, 29)
    assert pl_l[..., 3:6].abs().max().item() == 0.0
    assert pl_r[..., 3:6].abs().max().item() > 0.01

    # 9-ch metric geometry + NaN/Inf disparity safety regression test
    H_im, W_im = 64, 96
    K_rect = torch.tensor([[[180.0, 0.0, 48.0], [0.0, 180.0, 32.0], [0.0, 0.0, 1.0]]] * B)
    T_rect = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    T_rect[:, 0, 3] = 0.065
    il = torch.rand(B, 3, H_im, W_im) * 0.8 + 0.1
    ir = il.clone()
    disp_px = torch.full((B, H_im, W_im), 20.0)
    disp_zero = disp_px.clone()
    disp_nan = disp_px.clone()
    disp_zero[0, 32, 48] = 0.0
    disp_nan[0, 32, 48] = float("nan")
    disp_nan[0, 32, 49] = float("inf")
    disp_zero[0, 32, 49] = 0.0

    is_stereo = torch.tensor([True, False])
    g9_nan, Z_nan, mv_nan = build_9ch_metric_geom(il, ir, disp_nan, K_rect, K_rect, T_rect, is_stereo)
    g9_zero, Z_zero, mv_zero = build_9ch_metric_geom(il, ir, disp_zero, K_rect, K_rect, T_rect, is_stereo)
    assert torch.isfinite(g9_nan).all()
    assert torch.isfinite(Z_nan).all()
    assert torch.equal(g9_nan, g9_zero)
    assert torch.equal(Z_nan, Z_zero)
    assert torch.equal(mv_nan, mv_zero)
    assert mv_nan[0, 0, 32, 48].item() == 0.0
    assert mv_nan[1].sum().item() == 0.0
    assert g9_nan[1].abs().max().item() == 0.0

    geo_enc = PatchConvGeoEncoder(in_ch=9, d_model=64, grid_hw=(4, 6)).eval()
    assert torch.isfinite(geo_enc(g9_nan)).all()

    # Exact Z = fx * B / disp = 180 * 0.065 / 20 = 0.585 m on valid pixels
    valid0 = mv_nan[0, 0] > 0.5
    assert (Z_nan[0, 0][valid0] - 0.585).abs().max().item() < 1e-4

    # build_9ch_metric_geom_from_depth
    g9_d, z_d, mv_d = build_9ch_metric_geom_from_depth(il[:1], torch.full((1, H_im, W_im), 0.55), K_rect[:1])
    assert g9_d.shape == (1, 9, H_im, W_im) and (z_d[mv_d > 0.5] - 0.55).abs().max().item() < 1e-5

    # Non-finite disparity with nonzero dcx = cx_r - cx_l MUST NOT synthesize fake valid depth!
    K_r_dcx = K_rect.clone()
    K_r_dcx[:, 0, 2] = K_rect[:, 0, 2] + 48.0
    d_nan_only = torch.full((B, H_im, W_im), float("nan"))
    z_dcx = disparity_to_depth(d_nan_only, K_rect, K_r_dcx, T_rect)
    assert torch.isfinite(z_dcx).all() and z_dcx.abs().max().item() == 0.0
    il_nan = il.clone()
    il_nan[0, 0, 10, 10] = float("nan")
    g9_dcx, z9_dcx, mv9_dcx = build_9ch_metric_geom(il_nan, ir, d_nan_only, K_rect, K_r_dcx, T_rect, is_stereo)
    assert torch.isfinite(g9_dcx).all() and torch.isfinite(z9_dcx).all() and mv9_dcx.sum().item() == 0.0
    assert g9_dcx.abs().max().item() == 0.0

    # Tightened rectification checks: 0.47% fx mismatch (360 vs 361.7) MUST trigger rectification
    im0 = np.zeros((96, 128, 3), dtype=np.uint8)
    Kl_m = np.array([[360.0, 0.0, 64.0], [0.0, 360.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Kr_fx = np.array([[361.7, 0.0, 64.0], [0.0, 360.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Tr_h = np.eye(4, dtype=np.float64)
    Tr_h[0, 3] = 0.065
    rec_fx = rectify_stereo_if_needed(im0, im0, Kl_m, Kr_fx, Tr_h, target_hw=(96, 128))
    assert rec_fx["was_rectified"] is True

    # Zero-baseline and unequal eye resolution handling (must not crash cv2.stereoRectify)
    Tr_zero = np.eye(4, dtype=np.float64)
    rec_zero = rectify_stereo_if_needed(im0, im0[:48, :64], Kl_m, Kl_m, Tr_zero, target_hw=(96, 128))
    assert rec_zero["was_rectified"] is False and rec_zero["img_r"].shape == (96, 128, 3)

    # Unequal right-eye resolution on tilted stereo rig
    Tr_tilt = np.eye(4, dtype=np.float64)
    Tr_tilt[:3, :3] = R_np
    Tr_tilt[:3, 3] = [0.08, 0.003, -0.002]
    im_r_half = np.zeros((48, 64, 3), dtype=np.uint8)
    Kr_half = Kl_m.copy()
    Kr_half[0, :] *= 0.5
    Kr_half[1, :] *= 0.5
    rec_uneq = rectify_stereo_if_needed(im0, im_r_half, Kl_m, Kr_half, Tr_tilt, target_hw=(96, 128))
    assert rec_uneq["was_rectified"] is True and rec_uneq["img_r"].shape == (96, 128, 3)

    # Negative baseline (swapped eyes) MUST raise ValueError rather than silently producing invalid geometry
    Tr_neg = np.eye(4, dtype=np.float64)
    Tr_neg[0, 3] = -0.065
    raised_neg = False
    try:
        rectify_stereo_if_needed(im0, im0, Kl_m, Kl_m, Tr_neg, target_hw=(96, 128))
    except ValueError:
        raised_neg = True
    assert raised_neg

    # Already-rectified fast path (both 4:3 and 16:9 widescreen)
    rec_ok = rectify_stereo_if_needed(im0, im0, Kl_m, Kl_m, Tr_h, target_hw=(96, 128))
    assert rec_ok["was_rectified"] is False
    im_169 = np.zeros((72, 128, 3), dtype=np.uint8)
    Kl_169 = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 36.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rec_169 = rectify_stereo_if_needed(im_169, im_169, Kl_169, Kl_169, Tr_h, target_hw=(96, 128))
    assert rec_169["was_rectified"] is False

    # Tilted rig rectification + metric depth reprojection + single & batched un-rectification round-trip
    rec_t = rectify_stereo_if_needed(im0, im0, Kl_m, Kl_m, Tr_tilt, target_hw=(96, 128))
    assert rec_t["was_rectified"] is True
    assert abs(float(rec_t["T_r2l"][1, 3])) < 1e-5 and abs(float(rec_t["T_r2l"][2, 3])) < 1e-5

    from share.geometry import warp_depth_to_rectified
    z_plane = np.full((96, 128), 0.70, dtype=np.float32)
    z_warped = warp_depth_to_rectified(z_plane, Kl_m, rec_t["R_rect_L"], rec_t["K_l"], (96, 128))
    assert z_warped.shape == (96, 128) and np.isfinite(z_warped).all() and (z_warped > 0.0).any()

    x_orig = np.array([0.04, -0.03, 0.55], dtype=np.float32)
    x_rect = rec_t["R_rect_L"] @ x_orig
    assert np.abs(unrectify_points_and_orient(rec_t["R_rect_L"], xyz_rect=x_rect)["xyz"] - x_orig).max() < 1e-5

    # Batched (B, 2, 21, 3) un-rectification (both numpy and torch)
    R_batch = np.stack([rec_t["R_rect_L"], rec_t["R_rect_L"]], axis=0)
    pts_orig_b = np.random.default_rng(1).normal(size=(2, 2, 21, 3)).astype(np.float32)
    pts_rect_b = np.einsum("bij,bskj->bski", R_batch, pts_orig_b)
    un_np = unrectify_points_and_orient(R_batch, xyz_rect=pts_rect_b)["xyz"]
    assert np.abs(un_np - pts_orig_b).max() < 1e-5
    un_t = unrectify_points_and_orient(torch.from_numpy(R_batch), xyz_rect=torch.from_numpy(pts_rect_b))["xyz"]
    assert (un_t - torch.from_numpy(pts_orig_b)).abs().max().item() < 1e-5

    # Wrist-depth stats must remain strictly finite even if RGB contains a NaN pixel
    from share.geometry import sample_wrist_depth_and_stats
    il_w = il[:1].clone()
    il_w[0, 0, 32, 48] = float("nan")
    z_s, sv_s, stats6, iqr_s = sample_wrist_depth_and_stats(
        torch.full((1, 1, H_im, W_im), 0.55),
        torch.ones((1, 1, H_im, W_im)),
        torch.full((1, 1, H_im, W_im), 0.10),
        il_w,
        torch.tensor([[48.0, 48.0]]),
        torch.tensor([[32.0, 32.0]]),
    )
    assert torch.isfinite(z_s).all() and torch.isfinite(stats6).all() and torch.isfinite(iqr_s).all()

    # Exact 180-degree AND near-pi (178-degree) SO(3) logarithm round-trip in rotmat_to_axis_angle
    from share.mano_layer import axis_angle_to_rotmat, rotmat_to_axis_angle
    R_pi = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    aa_pi = rotmat_to_axis_angle(R_pi)
    assert abs(float(torch.linalg.norm(aa_pi).item()) - np.pi) < 1e-5
    assert (axis_angle_to_rotmat(aa_pi) - R_pi).abs().max().item() < 1e-5
    u_178 = torch.tensor([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    R_178 = axis_angle_to_rotmat(u_178 * float(np.deg2rad(178.0)))
    aa_178 = rotmat_to_axis_angle(R_178)
    assert (axis_angle_to_rotmat(aa_178) - R_178).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 3. CausalPoseResidualSmoother: T=1 Identity, Visibility Gate, Singular-6D Guard
# ---------------------------------------------------------------------------

def test_causal_pose_smoother_invariants_and_singular_guard():
    from share.mano_layer import DualHandMANO, axis_angle_to_rotmat, rot6d_to_rotmat
    from share.temporal_smoother import CausalPoseResidualSmoother, TemporalState

    smoother = CausalPoseResidualSmoother(d_model=512, max_alpha=0.70, max_dt_s=0.08)
    assert sum(p.numel() for p in smoother.parameters()) == 137_780

    B = 2
    eye6 = DualHandMANO.identity_rot6d().view(1, 1, 1, 6).expand(B, 2, 16, 6).clone()
    rm = rot6d_to_rotmat(eye6)
    t_curr = torch.tensor([[[0.1, -0.05, 0.55], [-0.1, 0.04, 0.60]]] * B)
    hctx = torch.randn(B, 2, 1024)
    pres = torch.tensor([[2.0, 2.0], [2.0, 2.0]])

    # Exact T=1 identity
    t_o, r6_o, did = smoother(t_curr, rm, eye6, hctx, pres, state=None)
    assert did is False
    assert torch.equal(t_o, t_curr) and torch.equal(r6_o, eye6)

    with torch.no_grad():
        smoother.mlp[-1].bias.fill_(0.5)

    prev_state = TemporalState(
        t_cam=t_curr + 0.04,
        rotmats_g=rm[:, :, 0],
        pres_logit=torch.tensor([[-2.0, 2.0], [2.0, 2.0]]),
        ts_s=torch.tensor([0.0, 0.0]),
        valid=torch.tensor([True, True]),
        vel_t=torch.zeros_like(t_curr),
        fp_6d=eye6[:, :, 1:],
    )

    # dt > 0.08s -> exact bypass (including float64 precision at large t = 1800s: 80.01 ms > 80 ms)
    t_far, r6_far, did_far = smoother(t_curr, rm, eye6, hctx, pres, state=prev_state, ts_curr_s=torch.tensor([0.20, 0.20]))
    assert did_far is False and torch.equal(t_far, t_curr) and torch.equal(r6_far, eye6)

    prev_large_t = TemporalState(
        t_cam=prev_state.t_cam,
        rotmats_g=prev_state.rotmats_g,
        pres_logit=prev_state.pres_logit,
        ts_s=torch.tensor([1800.0, 1800.0], dtype=torch.float64),
        valid=prev_state.valid,
        vel_t=prev_state.vel_t,
        fp_6d=prev_state.fp_6d,
    )
    t_lt, r6_lt, did_lt = smoother(
        t_curr, rm, eye6, hctx, pres, state=prev_large_t,
        ts_curr_s=torch.tensor([1800.08001, 1800.08001], dtype=torch.float64),
    )
    assert did_lt is False and torch.equal(t_lt, t_curr) and torch.equal(r6_lt, eye6)

    # Exact 12.5 FPS (80.0 ms) boundary must consistently enable smoothing without float ULP dropouts
    t_prev_125 = prev_large_t.ts_s
    for step_i in range(1, 10):
        st_125 = TemporalState(
            t_cam=prev_state.t_cam,
            rotmats_g=prev_state.rotmats_g,
            pres_logit=prev_state.pres_logit,
            ts_s=torch.full((B,), float(step_i - 1) / 12.5, dtype=torch.float64),
            valid=prev_state.valid,
            vel_t=prev_state.vel_t,
            fp_6d=prev_state.fp_6d,
        )
        _, _, did_125 = smoother(
            t_curr, rm, eye6, hctx, pres, state=st_125,
            ts_curr_s=torch.full((B,), float(step_i) / 12.5, dtype=torch.float64),
        )
        assert did_125 is True
    del t_prev_125

    # dt = 0.033s -> absent t-1 slot stays exact 0, visible slot updates
    t_sm, r6_sm, did_sm = smoother(t_curr, rm, eye6, hctx, pres, state=prev_state, ts_curr_s=torch.tensor([0.033, 0.033]))
    assert did_sm is True
    assert torch.equal(t_sm[0, 0], t_curr[0, 0]) and torch.equal(r6_sm[0, 0], eye6[0, 0])
    assert (t_sm[0, 1] - t_curr[0, 1]).abs().max().item() > 1e-3

    # Singular 6D rotation guard: 180-deg Z-rotation at alpha=0.5 collapses eye6 + 0.5*(R180 - eye6) -> zeros!
    R_180 = axis_angle_to_rotmat(torch.tensor([0.0, 0.0, float(np.pi)]))
    eye6_v = DualHandMANO.identity_rot6d()
    r6_180 = torch.cat((R_180[:, 0], R_180[:, 1]), dim=-1)
    degenerate = eye6_v + 0.5 * (r6_180 - eye6_v)  # exactly zero vector!
    R_safe = smoother._safe_rot6d_to_rotmat(degenerate.view(1, 1, 6))
    assert abs(float(torch.linalg.det(R_safe[0, 0]).item()) - 1.0) < 1e-6

    # Ordinary rotations: bit-exact parity with rot6d_to_rotmat
    torch.manual_seed(0)
    rand_aa = torch.randn(500, 3) * 0.7
    R_rand = axis_angle_to_rotmat(rand_aa)
    x_rand = torch.cat((R_rand[:, :, 0], R_rand[:, :, 1]), dim=-1)
    assert torch.equal(smoother._safe_rot6d_to_rotmat(x_rand), rot6d_to_rotmat(x_rand))


# ---------------------------------------------------------------------------
# 4. Full SHaReSystem, Exact Param Counts, Sparse-Stereo & Causal Invariance
# ---------------------------------------------------------------------------

def test_full_system_param_counts_causal_and_sparse_stereo(tmp_path: Path):
    from share.backbones import SharedDINOv3DualView, build_stereo_frontend
    from share.checkpoint import load_share_checkpoint
    from share.model import ImageQualityGate, build_share_from_config
    from share.runner import SHaReRunner

    mano_dir = _write_synthetic_mano_dir(tmp_path / "mano")
    cfg = _load_default_cfg()
    sparse_cfg = _load_sparse_cfg()

    dino = SharedDINOv3DualView(weights_path=None, grid_size=(24, 32), use_multiscale=True, device="cpu", vit_module=_DummyDINOv3ViT()).eval()
    qgate = ImageQualityGate().eval()
    system = build_share_from_config(cfg, mano_dir, dino_extractor=dino, quality_gate=qgate).eval()

    # Exact parameter counts & non-MANO key counts matching frozen SHaRe checkpoints
    assert len(system.head.mano.state_dict()) == 0
    assert sum(p.numel() for p in system.head.parameters()) == 36_368_255
    assert sum(p.numel() for p in system.quality_gate.parameters()) == 20_013
    assert sum(p.numel() for p in system.head.pose_smoother.parameters()) == 137_780
    assert len(system.head.state_dict()) == 287
    assert len(system.quality_gate.state_dict()) == 18

    # Verify strict=True loading works for BOTH clean (287-key) and legacy (331-key with MANO buffers) ckpts
    clean_ckpt = {
        "config": cfg,
        "head_state_dict": {k: v.clone() for k, v in system.head.state_dict().items()},
        "quality_gate_state_dict": {k: v.clone() for k, v in system.quality_gate.state_dict().items()},
        "dino_trainable_state_dict": {k: v.clone() for k, v in dino.state_dict().items()},
    }
    legacy_head = dict(clean_ckpt["head_state_dict"])
    for prefix in ("mano.", "point_first_head.mano."):
        for side in ("left.", "right."):
            for buf in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "faces", "parents", "hands_mean", "tip_ids", "joint_map", "eye3"):
                legacy_head[f"{prefix}{side}{buf}"] = torch.zeros(1)
    assert len(legacy_head) == 331

    sys_check = build_share_from_config(cfg, mano_dir, dino_extractor=None, quality_gate=ImageQualityGate()).eval()
    info_leg = load_share_checkpoint(sys_check, {**clean_ckpt, "head_state_dict": legacy_head}, strict=True)
    assert info_leg["ignored_mano_buffers"] == 44
    assert not info_leg["head_missing_keys"] and not info_leg["head_unexpected_keys"]

    # Strict checkpoint loading MUST reject missing DINOv3 weights when no base dino_ckpt was loaded
    dino_uninit = SharedDINOv3DualView(
        weights_path=None, grid_size=(24, 32), use_multiscale=True, device="cpu", vit_module=_DummyDINOv3ViT()
    ).eval()
    sys_dino_strict = build_share_from_config(cfg, mano_dir, dino_extractor=dino_uninit, quality_gate=ImageQualityGate()).eval()
    failed_missing_dino = False
    try:
        load_share_checkpoint(
            sys_dino_strict,
            {k: v for k, v in clean_ckpt.items() if k != "dino_trainable_state_dict"},
            strict=True,
        )
    except RuntimeError:
        failed_missing_dino = True
    assert failed_missing_dino

    # Direct SHaReSystem.forward MUST reject mismatched spatial resolution
    bad_hw_raised = False
    try:
        system(torch.rand(1, 3, 192, 256), None, torch.eye(3).unsqueeze(0))
    except ValueError:
        bad_hw_raised = True
    assert bad_hw_raised

    # Causal streaming: valid_t_seq=False must NOT poison next valid frame, and repeated T=1 calls advance default ts_s
    H, W = 384, 512
    K = torch.tensor([[[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]]])
    Tr = torch.eye(4).unsqueeze(0)
    Tr[:, 0, 3] = 0.065
    with torch.no_grad():
        system.head.pose_smoother.mlp[-1].bias.fill_(0.25)
        system.head.presence_head[-1].bias.fill_(2.0)

    T = 4
    torch.manual_seed(42)
    l_seq = torch.rand(1, T, 3, H, W)
    r_seq = torch.rand(1, T, 3, H, W)
    K_seq = K.unsqueeze(1).expand(1, T, 3, 3)
    Tr_seq = Tr.unsqueeze(1).expand(1, T, 4, 4)

    with torch.no_grad():
        out_seq = system.forward_sequence(l_seq, r_seq, K_seq, K_seq, Tr_seq)
        l_seq_mod = l_seq.clone()
        l_seq_mod[:, -1] = 0.0
        out_seq_mod = system.forward_sequence(l_seq_mod, r_seq, K_seq, K_seq, Tr_seq)
        assert (out_seq["joints21"][:, :-1] - out_seq_mod["joints21"][:, :-1]).abs().max().item() < 1e-6

        out_t1 = system.forward_sequence(l_seq, r_seq, K_seq, K_seq, Tr_seq, force_t1_bypass=True)
        assert (out_seq["joints21"][:, 0] - out_t1["joints21"][:, 0]).abs().max().item() < 1e-6

        # Invalid frame at t=1 must leave returned state invalid when t=1 is last, and must NOT smooth t=2
        vt = torch.tensor([[True, False, True, True]])
        o_inv = system.forward_sequence(l_seq, r_seq, K_seq, K_seq, Tr_seq, valid_t_seq=vt)
        assert (o_inv["joints21"][:, 2] - out_t1["joints21"][:, 2]).abs().max().item() < 1e-6
        o_pad_end = system.forward_sequence(
            l_seq[:, :2], r_seq[:, :2], K_seq[:, :2], K_seq[:, :2], Tr_seq[:, :2],
            valid_t_seq=torch.tensor([[True, False]]), return_final_state=True
        )
        assert bool(o_pad_end["final_state"].valid[0].item()) is False

        # Repeated T=1 calls with init_state and ts_seq_s=None must match T=2 rollout exactly
        o_step0 = system.forward_sequence(
            l_seq[:, 0:1], r_seq[:, 0:1], K_seq[:, 0:1], K_seq[:, 0:1], Tr_seq[:, 0:1], return_final_state=True
        )
        o_step1 = system.forward_sequence(
            l_seq[:, 1:2], r_seq[:, 1:2], K_seq[:, 1:2], K_seq[:, 1:2], Tr_seq[:, 1:2],
            init_state=o_step0["final_state"], return_final_state=True
        )
        assert (o_step1["joints21"][:, 0] - out_seq["joints21"][:, 1]).abs().max().item() < 1e-6

        # forward_routed MUST propagate frontend ValueError instead of swallowing and retrying
        def _failing_fe(left_01, right_01, K_l, K_r, T_r2l, frame_indices=None):
            raise ValueError("intentional frontend failure")

        err_propagated = False
        try:
            system.forward_routed(
                left_01=torch.rand(2, 3, H, W),
                right_01=torch.rand(2, 3, H, W),
                K_l=K.expand(2, 3, 3),
                K_r=K.expand(2, 3, 3),
                T_r2l=Tr.expand(2, 4, 4),
                view_flags=torch.tensor([[True, True, True], [True, True, True]]),
                stereo_frontend=_failing_fe,
                use_quality_gate=False,
                frame_indices=[0, 1],
            )
        except ValueError as exc:
            err_propagated = "intentional frontend failure" in str(exc)
        assert err_propagated

        # Symmetric SE(3) forward_routed across all 4 routes (stereo, mono_l, mono_r, none) + +inf sanitization
        vf = torch.tensor([[True, True, True], [True, False, False], [False, True, True], [False, False, False]])
        il_r = torch.rand(4, 3, H, W)
        il_r[0, 0, 5, 5] = float("inf")
        ro = system.forward_routed(
            left_01=il_r,
            right_01=torch.rand(4, 3, H, W),
            K_l=K.expand(4, 3, 3),
            K_r=K.expand(4, 3, 3),
            T_r2l=Tr.expand(4, 4, 4),
            view_flags=vf,
            stereo_frontend=None,
            use_quality_gate=False,
        )
        assert ro["route_id"].tolist() == [0, 1, 2, 3]
        assert torch.isfinite(ro["joints21"]).all()
        assert float(ro["pres_logit"][3].max().item()) <= -19.0

    # End-to-end SHaReRunner test: Sparse Stereo (stereo_backend="none"), Mono, Left-Blind, Hot-Swap, & T=1 isolation
    ckpt_p = tmp_path / "share_test.pt"
    torch.save(clean_ckpt, str(ckpt_p))
    orig_init = SharedDINOv3DualView.__init__

    def _patched_init(self, *args, **kwargs):
        kwargs["vit_module"] = _DummyDINOv3ViT()
        return orig_init(self, *args, **kwargs)

    SharedDINOv3DualView.__init__ = _patched_init
    try:
        sparse_cfg_p = tmp_path / "share_sparse.yaml"
        sparse_cfg_p.write_text(yaml.safe_dump(sparse_cfg))
        runner = SHaReRunner(ckpt_path=ckpt_p, mano_dir=mano_dir, device="cpu", config_path=sparse_cfg_p)
        assert runner.stereo_frontend is None

        rng = np.random.default_rng(11)
        left_clip = rng.integers(30, 220, size=(3, H, W, 3), dtype=np.uint8)
        right_clip_a = rng.integers(30, 220, size=(3, H, W, 3), dtype=np.uint8)
        right_clip_b = rng.integers(0, 255, size=(3, H, W, 3), dtype=np.uint8)
        K_np = np.array([[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        Tr_np = np.eye(4, dtype=np.float32)
        Tr_np[0, 3] = 0.065

        # Sparse-Stereo: no depth frontend, yet right-eye surface features MUST be active (vis_r > 0)
        # Perturb zero-initialized residual projections with deterministic non-uniform weights.
        with torch.no_grad():
            g = torch.Generator().manual_seed(99)
            runner.system.head.surface_sampler.joint_res_proj.weight.normal_(0.0, 0.05, generator=g)
            runner.system.head.surface_sampler.attn_res_proj.weight.normal_(0.0, 0.05, generator=g)
            runner.system.head.surface_refiner.delta_t_head[-1].weight.normal_(0.0, 0.05, generator=g)
        hooks = []
        h = runner.system.head.surface_sampler.register_forward_hook(
            lambda _m, _i, out: hooks.append((float(out[1]["vis_r"].sum().item()), float(out[1]["z_val"].sum().item())))
        )
        try:
            pred_sparse_a = runner.predict_clip(left_clip, right_clip_a, K_np, K_np, Tr_np, mode="clean", batch_size=3)
            pred_sparse_b = runner.predict_clip(left_clip, right_clip_b, K_np, K_np, Tr_np, mode="clean", batch_size=3)
        finally:
            h.remove()
        assert any(vr > 0.0 and zv == 0.0 for vr, zv in hooks)
        assert np.max(np.abs(pred_sparse_a["joints_op21"] - pred_sparse_b["joints_op21"])) > 0.0

        # Single-frame predict_frame matches frame 0 of clip with force_t1_bypass=True
        pred_f0 = runner.predict_frame(left_clip[0], K_np, right_clip_a[0], K_np, Tr_np, mode="clean")
        pred_t1 = runner.predict_clip(left_clip, right_clip_a, K_np, K_np, Tr_np, mode="clean", force_t1_bypass=True)
        assert np.max(np.abs(pred_f0["joints_op21"] - pred_t1["joints_op21"][0])) < 1e-6

        # Right-Blind == Mono-Left bit-exact parity
        pred_rb = runner.predict_clip(left_clip, right_clip_a, K_np, K_np, Tr_np, mode="right_blackout")
        pred_ml = runner.predict_clip(left_clip, None, K_np, None, None, mode="mono_left")
        assert np.array_equal(pred_rb["joints_op21"], pred_ml["joints_op21"])

        # Left-Blind SE(3) fallback
        pred_lb = runner.predict_clip(left_clip, right_clip_a, K_np, K_np, Tr_np, mode="left_blackout")
        assert pred_lb["joints_op21"].shape == (3, 2, 21, 3) and np.isfinite(pred_lb["joints_op21"]).all()

        # Hot-swap to DepthPro2MonoFrontend -> strict vis_r=0 and 0.0 right-eye invariance
        dp2_fe = build_stereo_frontend(
            "depthpro2_mono",
            device="cpu",
            c_warp_val=0.15,
            model_fn=lambda l01, Kl: torch.full((l01.shape[0], l01.shape[2], l01.shape[3]), 0.60),
        )
        runner.set_stereo_frontend(dp2_fe)
        assert runner.system.head.mono_depth_override is True
        assert runner.system.head.use_right_surface_feat is False
        dp2_hooks = []
        h2 = runner.system.head.surface_sampler.register_forward_hook(
            lambda _m, _i, out: dp2_hooks.append((float(out[1]["vis_r"].abs().max().item()), float(out[1]["z_val"].sum().item())))
        )
        try:
            p_dp2_a = runner.predict_clip(left_clip, right_clip_a, K_np, K_np, Tr_np, mode="clean", batch_size=3)
            p_dp2_b = runner.predict_clip(left_clip, right_clip_b, K_np, K_np, Tr_np, mode="clean", batch_size=3)
        finally:
            h2.remove()
        assert np.array_equal(p_dp2_a["joints_op21"], p_dp2_b["joints_op21"])
        assert all(vr == 0.0 for vr, _ in dp2_hooks) and any(zv > 0.0 for _, zv in dp2_hooks)

        # Strict monocular invariance even when rectify_stereo=True and right calibration is rotated!
        Tr_rot = Tr_np.copy()
        R_yaw, _ = cv2.Rodrigues(np.array([0.0, 0.08, 0.0], dtype=np.float64))
        Tr_rot[:3, :3] = R_yaw.astype(np.float32)
        p_dp2_rot = runner.predict_clip(left_clip, right_clip_b, K_np, K_np, Tr_rot, mode="clean", rectify_stereo=True, batch_size=3)
        assert np.array_equal(p_dp2_a["joints_op21"], p_dp2_rot["joints_op21"])

        # Consecutive predict_frame calls advance PrecomputedStereoFrontend cursor cleanly across
        # both rectified unrectified-depth reprojection and skipped/fallback frames (stereo -> mono -> stereo)!
        from share.backbones import PrecomputedStereoFrontend
        fe_seq_f = PrecomputedStereoFrontend(
            array=np.stack([np.full((H, W), 0.50 + 0.10 * i, dtype=np.float32) for i in range(3)], axis=0),
            value_kind="depth",
            in_unrectified_frame=True,
            device="cpu",
        )
        fetched_idx = []
        orig_fetch = fe_seq_f._fetch_batch

        def _rec_fetch(*args, **kwargs):
            res = orig_fetch(*args, **kwargs)
            fetched_idx.extend(res[2])
            return res

        fe_seq_f._fetch_batch = _rec_fetch
        runner.set_stereo_frontend(fe_seq_f)
        runner.predict_frame(left_clip[0], K_np, right_clip_a[0], K_np, Tr_rot, mode="clean", rectify_stereo=True)
        runner.predict_frame(left_clip[1], K_np, right_clip_a[1], K_np, Tr_rot, mode="right_blackout", rectify_stereo=True)
        runner.predict_frame(left_clip[2], K_np, right_clip_a[2], K_np, Tr_rot, mode="clean", rectify_stereo=True)
        assert fetched_idx == [0, 2] and fe_seq_f._cursor == 3

        # Hot-swap back to None restores default flags cleanly
        runner.set_stereo_frontend(None)
        assert runner.system.head.mono_depth_override is False
        assert runner.system.head.use_right_surface_feat is True

        # RGB-only mono_left is also bit-exact invariant to rectify_stereo=True + rotated right extrinsics
        p_ml_rot = runner.predict_clip(left_clip, right_clip_b, K_np, K_np, Tr_rot, mode="mono_left", rectify_stereo=True, batch_size=3)
        assert np.array_equal(pred_ml["joints_op21"], p_ml_rot["joints_op21"])

        # mode="clean" without stereo inputs MUST raise ValueError once mono-depth frontend is cleared
        clean_missing_raised = False
        try:
            runner.predict_clip(left_clip, None, K_np, None, None, mode="clean")
        except ValueError:
            clean_missing_raised = True
        assert clean_missing_raised
    finally:
        SharedDINOv3DualView.__init__ = orig_init


# ---------------------------------------------------------------------------
# 5. Pluggable Depth Frontends & Hole-Preserving Disparity Resize
# ---------------------------------------------------------------------------

def test_pluggable_frontends_and_hole_preserving_resize(tmp_path: Path):
    from share.backbones import PrecomputedStereoFrontend, build_stereo_frontend

    B, H, W = 2, 64, 96
    il = torch.rand(B, 3, H, W) * 0.8 + 0.1
    ir = il.clone()
    K = torch.tensor([[[180.0, 0.0, 48.0], [0.0, 180.0, 32.0], [0.0, 0.0, 1.0]]] * B)
    Tr = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    Tr[:, 0, 3] = 0.065

    # Hole-preserving 2x upsample: a single 0-hole in low-res disparity MUST NOT smear bogus depths!
    disp_lr = np.full((B, H // 2, W // 2), 10.0, dtype=np.float32)
    disp_lr[0, 16, 24] = 0.0  # missing disparity hole
    disp_npy = tmp_path / "disp_hole.npy"
    np.save(str(disp_npy), disp_lr)
    fe_hole = build_stereo_frontend("precomputed", source_path=disp_npy, device="cpu")
    out_h = fe_hole(il, ir, K, K, Tr)
    # Valid pixels outside the hole have exact Z = 180 * 0.065 / 20.0 = 0.585 m (never inflated!)
    valid_h = out_h["m_valid"][0, 0] > 0.5
    assert valid_h.any()
    assert (out_h["Z_map"][0, 0][valid_h] - 0.585).abs().max().item() < 1e-4
    # Pixels directly over the hole are masked invalid
    assert out_h["m_valid"][0, 0, 32, 48].item() == 0.0

    # Precomputed (N, 1, H0, W0) 4D array at non-native resolution must NOT crash F.interpolate
    depth_4d = np.full((B, 1, H // 2, W // 2), 0.75, dtype=np.float32)
    fe_4d = PrecomputedStereoFrontend(array=depth_4d, value_kind="depth", device="cpu")
    out_4d = fe_4d(il, ir, K, K, Tr)
    assert (out_4d["Z_map"][out_4d["m_valid"] > 0.5] - 0.75).abs().max().item() < 1e-4

    # Dual-key .npz containing both disp_px and depth_m must honor value_kind="depth" explicitly
    dual_npz = tmp_path / "dual.npz"
    np.savez(
        str(dual_npz),
        disp_px=np.full((B, H, W), 10.0, dtype=np.float32),
        depth_m=np.full((B, H, W), 0.75, dtype=np.float32),
    )
    fe_z = PrecomputedStereoFrontend(source_path=dual_npz, value_kind="depth", device="cpu")
    out_z = fe_z(il, ir, K, K, Tr)
    assert (out_z["Z_map"][out_z["m_valid"] > 0.5] - 0.75).abs().max().item() < 1e-4

    # Disparity-only .npz with mono_depth=True MUST raise ValueError (never coerce disparity px to metres!)
    disp_only_npz = tmp_path / "disp_only.npz"
    np.savez(str(disp_only_npz), disp_px=np.full((B, H, W), 2.5, dtype=np.float32))
    raised_mono_disp = False
    try:
        PrecomputedStereoFrontend(source_path=disp_only_npz, value_kind="auto", mono_depth=True, device="cpu")
    except ValueError:
        raised_mono_disp = True
    assert raised_mono_disp

    # Metric depth with mismatched horizontal principal points (cx_r - cx_l = 48, raw disp < 0, d_eff > 1) stays valid
    K_l_cx = torch.tensor([[[360.0, 0.0, 24.0], [0.0, 360.0, 32.0], [0.0, 0.0, 1.0]]] * B)
    K_r_cx = torch.tensor([[[360.0, 0.0, 72.0], [0.0, 360.0, 32.0], [0.0, 0.0, 1.0]]] * B)
    fe_cx = PrecomputedStereoFrontend(array=np.full((B, H, W), 0.60, dtype=np.float32), value_kind="depth", device="cpu")
    out_cx = fe_cx(il, ir, K_l_cx, K_r_cx, Tr)
    assert out_cx["m_valid"].sum().item() > 0
    assert (out_cx["Z_map"][out_cx["m_valid"] > 0.5] - 0.60).abs().max().item() < 1e-4

    # Multi-clip evaluator must reject reusing a single precomputed file across multiple clips
    from scripts.eval_benchmarks import _resolve_precomputed_for_clip
    raised_multi = False
    try:
        _resolve_precomputed_for_clip(dual_npz, "clip1", n_clips=2)
    except ValueError:
        raised_multi = True
    assert raised_multi

    # Mixed has_stereo alignment: frame 0 stereo, frame 1 mono, frame 2 stereo MUST read disp[2]=30 (not disp[1]=20)!
    disp3 = np.stack(
        [
            np.full((H, W), 10.0, dtype=np.float32),
            np.full((H, W), 20.0, dtype=np.float32),
            np.full((H, W), 30.0, dtype=np.float32),
        ],
        axis=0,
    )
    fe_align = PrecomputedStereoFrontend(array=disp3, value_kind="disparity", device="cpu")
    il3 = torch.rand(3, 3, H, W) * 0.8 + 0.1
    out_al = fe_align(
        il3, il3, K[:1].expand(3, 3, 3), K[:1].expand(3, 3, 3), Tr[:1].expand(3, 4, 4),
        has_stereo=torch.tensor([True, False, True]),
    )
    assert (out_al["disp_px"][0] - 10.0).abs().max().item() < 1e-5
    assert out_al["disp_px"][1].abs().max().item() == 0.0
    assert (out_al["disp_px"][2] - 30.0).abs().max().item() < 1e-5

    # DepthPro2MonoFrontend with unbatched (3, 3) K_l and .to("cpu") device synchronization
    fe_dp2_u = build_stereo_frontend(
        "depthpro2_mono",
        device="cuda",  # deliberate non-CPU initial device; .to("cpu") + model_fn must run cleanly on CPU!
        model_fn=lambda l01, Kl: torch.full((l01.shape[0], l01.shape[2], l01.shape[3]), 0.60),
    ).to("cpu")
    assert fe_dp2_u.device == torch.device("cpu")
    out_dp2_u = fe_dp2_u(il[:1], None, K[0], None, None)
    assert (out_dp2_u["Z_map"][out_dp2_u["m_valid"] > 0.5] - 0.60).abs().max().item() < 1e-4

    # Fast-FoundationStereo bs<=4 micro-batch guard & .to("cpu") device sync
    seen_bs = []

    def _ffs_fn(l255: torch.Tensor, _r255: torch.Tensor) -> torch.Tensor:
        seen_bs.append(int(l255.shape[0]))
        assert l255.shape[0] <= 4
        return torch.full((l255.shape[0], l255.shape[2], l255.shape[3]), 18.0)

    fe_ffs = build_stereo_frontend("fast_foundationstereo", device="cuda", max_batch_size=4, model_fn=_ffs_fn).to("cpu")
    assert fe_ffs.device == torch.device("cpu")
    il6 = torch.rand(6, 3, H, W) * 0.8 + 0.1
    out_ffs = fe_ffs(il6, il6, K[:1].expand(6, 3, 3), K[:1].expand(6, 3, 3), Tr[:1].expand(6, 4, 4))
    assert seen_bs == [4, 2] and out_ffs["geom9"].shape == (6, 9, H, W)

    # S2M2 [0, 255] scaling check
    s2m2_max = []
    fe_s2m2 = build_stereo_frontend(
        "s2m2",
        device="cpu",
        model_fn=lambda l, r: (s2m2_max.append(float(l.max().item())), torch.full((l.shape[0], l.shape[2], l.shape[3]), 18.0))[1],
    )
    fe_s2m2(il, ir, K, K, Tr)
    assert s2m2_max[0] > 50.0


# ---------------------------------------------------------------------------
# 6. Paper-Protocol Metrics Verification (IoU>0.05, Abs-p, Non-Wrist RR, Masked NaN)
# ---------------------------------------------------------------------------

def test_paper_metrics_protocol_and_edge_cases():
    from collections import Counter
    from share.metrics import score_clip, score_clip_stats, summarize_stats

    N = 4
    K = np.array([[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    gt = np.random.default_rng(0).uniform(-0.05, 0.05, size=(N, 2, 21, 3)).astype(np.float32)
    gt[..., 2] += 0.55
    mask = np.ones((N, 2, 21), dtype=bool)
    score = np.ones((N, 2), dtype=np.float32)

    # Exact match -> 0 error, 100% F1
    m_exact = score_clip(gt, gt, mask, score, K)
    assert m_exact["abs_mpjpe_mm"] < 1e-6
    assert m_exact["abs_p_mm"] < 1e-6
    assert m_exact["rr_mpjpe_mm"] < 1e-6
    assert m_exact["pa_mpjpe_mm"] < 1e-6
    assert m_exact["f1_pct"] == 100.0

    # Control 1: Disjoint 2D box (350 mm X shift) -> 0 TP, penalized Abs-p computed!
    pred_far = gt.copy()
    pred_far[..., 0] += 0.35
    m_far = score_clip(pred_far, gt, mask, score, K)
    assert m_far["tp_hands"] == 0
    assert m_far["abs_mpjpe_mm"] is None
    assert m_far["abs_p_mm"] is not None and m_far["abs_p_mm"] > 0.0

    # Control 2: Masked NaN joint (e.g. unannotated thumb CMC on HOT3D) MUST NOT drop the hand!
    gt_hot3d = gt.copy()
    mask_hot3d = mask.copy()
    gt_hot3d[:, :, 1, :] = np.nan
    mask_hot3d[:, :, 1] = False
    m_hot3d = score_clip(gt, gt_hot3d, mask_hot3d, score, K)
    assert m_hot3d["gt_hands"] == N * 2 and m_hot3d["tp_hands"] == N * 2
    assert m_hot3d["abs_mpjpe_mm"] < 1e-6

    # Control 3: Wrist-relative RR excludes wrist (index 0): shifting joints 1..20 by 21mm gives RR=21.0mm, Abs=20.0mm
    pred_rr = gt.copy()
    pred_rr[:, :, 1:, 0] += 0.021
    m_rr = score_clip(pred_rr, gt, mask, score, K)
    assert abs(m_rr["rr_mpjpe_mm"] - 21.0) < 1e-4
    assert abs(m_rr["abs_mpjpe_mm"] - 20.0) < 1e-4

    # Control 4: Multi-clip additive pooling matches concatenated clip scoring identically,
    # including exact zero-error clips where Counter.__add__ drops 0.0-sum keys!
    s1 = score_clip_stats(pred_rr[:2], gt[:2], mask[:2], score[:2], K)
    s2 = score_clip_stats(pred_rr[2:], gt[2:], mask[2:], score[2:], K)
    pooled = summarize_stats(Counter(s1) + Counter(s2))
    for k in ("abs_mpjpe_mm", "rr_mpjpe_mm", "pa_mpjpe_mm", "abs_p_mm", "root_z_mae_mm", "f1_pct"):
        assert abs(pooled[k] - m_rr[k]) < 1e-9

    z1 = score_clip_stats(gt[:2], gt[:2], mask[:2], score[:2], K)
    z2 = score_clip_stats(gt[2:], gt[2:], mask[2:], score[2:], K)
    pooled_zero = summarize_stats(Counter(z1) + Counter(z2))
    assert pooled_zero["abs_mpjpe_mm"] == 0.0 and pooled_zero["abs_p_mm"] == 0.0

    # Control 5: Non-finite (+inf / NaN) confidence MUST NOT be treated as a valid detection
    inf_score = np.full((N, 2), np.inf, dtype=np.float32)
    m_inf = score_clip(gt, gt, mask, inf_score, K)
    assert m_inf["pred_hands"] == 0 and m_inf["tp_hands"] == 0 and m_inf["f1_pct"] == 0.0


# ---------------------------------------------------------------------------
# 7. 778v MANO Mesh Renderer
# ---------------------------------------------------------------------------

def test_778v_renderer(tmp_path: Path):
    from share.mano_layer import DualHandMANO
    from share.visualize import (
        LEFT_HAND_BGR,
        RIGHT_HAND_BGR,
        render_mano_mesh_overlay_bgr,
        render_mano_mesh_overlay_rgb,
    )

    assert LEFT_HAND_BGR == (255, 125, 35)
    assert RIGHT_HAND_BGR == (35, 155, 255)

    mano_dir = _write_synthetic_mano_dir(tmp_path / "mano_vis")
    mano = DualHandMANO(mano_dir / "MANO_LEFT.pkl", mano_dir / "MANO_RIGHT.pkl")
    eye6 = DualHandMANO.identity_rot6d().view(1, 1, 1, 6).expand(1, 2, 16, 6)
    verts = mano(eye6, torch.zeros(1, 2, 10), torch.tensor([[[-0.08, 0.0, 0.45], [0.08, 0.0, 0.45]]]))["verts"][0].numpy()
    K = np.array([[360.0, 0.0, 256.0], [0.0, 360.0, 192.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    blank = np.zeros((384, 512, 3), dtype=np.uint8)

    ov_rgb = render_mano_mesh_overlay_rgb(blank, verts, mano.left.faces.numpy(), mano.right.faces.numpy(), K)
    assert ov_rgb.shape == (384, 512, 3) and ov_rgb.dtype == np.uint8
    assert ov_rgb[:, :256, 2].astype(np.float32).sum() > ov_rgb[:, :256, 0].astype(np.float32).sum()
    assert ov_rgb[:, 256:, 0].astype(np.float32).sum() > ov_rgb[:, 256:, 2].astype(np.float32).sum()
    ov_bgr = render_mano_mesh_overlay_bgr(blank, verts, mano.left.faces.numpy(), mano.right.faces.numpy(), K)
    assert np.array_equal(cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB), ov_rgb)


# ---------------------------------------------------------------------------
# 8. Packaging & Asset Hygiene
# ---------------------------------------------------------------------------

def test_packaging_and_asset_hygiene():
    assert (REPO_ROOT / "assets" / "teaser.png").is_file()
    assert (REPO_ROOT / "assets" / "overview.png").is_file()
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "LICENSE_WEIGHTS.md").is_file()
    assert (REPO_ROOT / "configs" / "share.yaml").is_file()
    assert (REPO_ROOT / "configs" / "share_sparse.yaml").is_file()

    # Ensure no model/asset binaries are bundled inside code/config/benchmark directories
    # (user-downloaded assets/mano/MANO_*.pkl and local checkpoints at repo root are allowed and gitignored).
    code_dirs = (
        REPO_ROOT / "share",
        REPO_ROOT / "scripts",
        REPO_ROOT / "configs",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "tests",
    )
    bundled_binaries = [
        str(p.relative_to(REPO_ROOT))
        for d in code_dirs
        for p in sorted(d.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".pkl", ".pt", ".pth", ".ckpt", ".safetensors")
    ]
    assert not bundled_binaries, f"Unexpected bundled model/asset binaries in code dirs: {bundled_binaries}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def _subdir(name: str) -> Path:
            d = tmp / name
            d.mkdir(parents=True, exist_ok=True)
            return d

        tests = [
            ("test_clean_imports_and_configs", lambda: test_clean_imports_and_configs()),
            ("test_geometry_triangulation_nan_guard_and_rectification", lambda: test_geometry_triangulation_nan_guard_and_rectification()),
            ("test_causal_pose_smoother_invariants_and_singular_guard", lambda: test_causal_pose_smoother_invariants_and_singular_guard()),
            ("test_full_system_param_counts_causal_and_sparse_stereo", lambda: test_full_system_param_counts_causal_and_sparse_stereo(_subdir("sys"))),
            ("test_pluggable_frontends_and_hole_preserving_resize", lambda: test_pluggable_frontends_and_hole_preserving_resize(_subdir("fe"))),
            ("test_paper_metrics_protocol_and_edge_cases", lambda: test_paper_metrics_protocol_and_edge_cases()),
            ("test_778v_renderer", lambda: test_778v_renderer(_subdir("vis"))),
            ("test_packaging_and_asset_hygiene", lambda: test_packaging_and_asset_hygiene()),
        ]
        for name, fn in tests:
            fn()
            print(f"PASS  {name}")
        print(f"\nAll {len(tests)} tests passed.")
