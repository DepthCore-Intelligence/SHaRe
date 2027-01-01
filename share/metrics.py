"""Standardized 3D hand reconstruction and detection metrics matching the SHaRe paper protocol.

Protocol summary:
  - Scores ground-truth hands with at least 3 valid finite joints (e.g. projecting inside the left image).
  - Matches same-handedness predicted hands (`score >= pres_thr` and finite) via 10%-padded 2D projected
    joint bounding boxes with `IoU > 0.05`.
  - Computes pooled metrics across clips using exact additive sufficient statistics:
      * `abs_mpjpe_mm`: camera-space Abs-MPJPE pooled equally over all valid joints of matched hands.
      * `abs_p_mm`: missing-hand penalized Abs-MPJPE averaged equally per GT hand instance (each
        matched hand normalized by its valid joints; missed GT hands placed at `(0, 0, 0.5)` m).
      * `rr_mpjpe_mm`: wrist-relative MPJPE pooled over valid non-wrist joints (`1..20`) when wrist (`0`) is valid.
      * `pa_mpjpe_mm`: Procrustes-aligned MPJPE over matched hands with at least 5 valid joints.
      * `root_z_mae_mm`: wrist-depth MAE pooled over matched hands with valid wrist (`0`).
      * `tip_abs_mm`, `epe_2d_px`, `f1_pct`, `recall_pct`, `precision_pct`, `jitter_mm`, and `tip_jitter_mm`.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

TIP_INDICES = (4, 8, 12, 16, 20)
MISS_REF_POS_M = np.array([0.0, 0.0, 0.5], dtype=np.float64)


def compute_hand_bboxes_2d(
    points: np.ndarray,
    valid: np.ndarray,
    K: np.ndarray,
    pad_frac: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project valid 3D joints `(T, 2, 21, 3)` through `K` `(T, 3, 3)` into padded 2D boxes."""
    z = np.maximum(points[..., 2:3], 0.01)
    xy = points[..., :2] / z
    xy = xy * K[:, None, None, [0, 1], [0, 1]] + K[:, None, None, :2, 2]
    lo = np.where(valid[..., None], xy, np.inf).min(axis=-2)
    hi = np.where(valid[..., None], xy, -np.inf).max(axis=-2)
    has_any = valid.any(axis=-1)[..., None]
    lo = np.where(has_any, lo, 0.0)
    hi = np.where(has_any, hi, 0.0)
    pad = (hi - lo) * float(pad_frac)
    return lo - pad, hi + pad


def procrustes_align_single(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity Procrustes alignment `(s, R, t)` with `det(R) = +1` mapping `pred` onto `gt`."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    mu_p = p.mean(axis=0, keepdims=True)
    mu_g = g.mean(axis=0, keepdims=True)
    pc = p - mu_p
    gc = g - mu_g
    var_p = float((pc * pc).sum())
    if var_p < 1e-12:
        return p - mu_p + mu_g
    u, s, vt = np.linalg.svd(pc.T @ gc)
    if np.linalg.det(vt.T @ u.T) < 0.0:
        vt[-1, :] *= -1.0
        s[-1] *= -1.0
    scale = float(s.sum()) / var_p
    return scale * (pc @ (u @ vt)) + mu_g


def _jitter_stats(
    pred: np.ndarray,
    present: np.ndarray,
    timestamp_ns: Optional[np.ndarray],
) -> Tuple[float, float, int]:
    """Sum per-time all-joint and fingertip jitter over continuous runs of at least five frames."""
    bounds = [0, len(pred)]
    if timestamp_ns is not None:
        ts = np.asarray(timestamp_ns)
        if ts.shape != (len(pred),) or ts.dtype.kind not in "iuf" or not np.isfinite(ts).all():
            raise ValueError(f"Expected finite numeric timestamp_ns of shape ({len(pred)},), got {ts.shape}")
        delta_ns = np.diff(ts.astype(np.float64))
        cuts = np.flatnonzero((delta_ns <= 0) | (delta_ns > 500_000_000)) + 1
        bounds = [0, *cuts, len(pred)]

    jitter_sum = tip_sum = 0.0
    count = 0
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end - start < 5:
            continue
        valid = present[start:end]
        three_valid = valid[:-2] & valid[1:-1] & valid[2:]
        hands_per_time = three_valid.sum(axis=1)
        keep = hands_per_time > 0
        # Ignore absent or nonfinite hands before computing second differences.
        segment = np.where(valid[..., None, None], pred[start:end], 0.0)
        accel = segment[2:] - 2.0 * segment[1:-1] + segment[:-2]
        mm = 1000.0 * np.linalg.norm(accel, axis=-1)
        mm = np.where(three_valid[..., None], mm, 0.0)
        # Every valid time contributes once, including times with just one hand.
        joint_means = mm[keep].sum(axis=1) / hands_per_time[keep, None]
        jitter_sum += float(joint_means.mean(axis=1).sum())
        tip_sum += float(joint_means[:, TIP_INDICES].mean(axis=1).sum())
        count += int(keep.sum())
    return jitter_sum, tip_sum, count


def score_clip_stats(
    pred_joints: np.ndarray,
    gt_joints: np.ndarray,
    gt_valid: np.ndarray,
    pred_score: np.ndarray,
    K_l: np.ndarray,
    pres_thr: float = 0.5,
    iou_thr: float = 0.05,
    timestamp_ns: Optional[np.ndarray] = None,
) -> Counter:
    """Compute exact additive evaluation statistics for one clip.

    Args:
        pred_joints: `(T, 2, 21, 3)` predicted OpenPose21 joints in left-camera metres.
        gt_joints: `(T, 2, 21, 3)` ground-truth OpenPose21 joints in left-camera metres.
        gt_valid: `(T, 2, 21)` per-joint bool mask (or `(T, 2)` per-hand bool mask).
        pred_score: `(T, 2)` hand presence probabilities (or bool mask; treated as `{0.0, 1.0}`).
        K_l: `(T, 3, 3)` or `(3, 3)` left-camera intrinsics matching the evaluation frame.
        pres_thr: presence score threshold (default `0.5`).
        iou_thr: 2D projected bounding-box IoU matching threshold (default `0.05`).
        timestamp_ns: optional `(T,)` frame timestamps in nanoseconds. Jitter splits at
            nonpositive intervals or gaps above 0.5 s. Without timestamps, the clip is one run.
    """
    p = np.asarray(pred_joints, dtype=np.float64)
    g = np.asarray(gt_joints, dtype=np.float64)
    if p.shape != g.shape or p.ndim != 4 or p.shape[1:] != (2, 21, 3) or len(p) == 0:
        raise ValueError(f"Expected matching (T, 2, 21, 3) arrays with T > 0, got pred={p.shape}, gt={g.shape}")
    T = len(p)

    gv = np.asarray(gt_valid)
    if gv.shape == (T, 2):
        mask = np.broadcast_to(gv.astype(bool)[..., None], (T, 2, 21)).copy()
    elif gv.shape == (T, 2, 21):
        mask = gv.astype(bool).copy()
    else:
        raise ValueError(f"Expected gt_valid shape {(T, 2, 21)} or {(T, 2)}, got {gv.shape}")

    conf = np.asarray(pred_score, dtype=np.float64)
    if conf.shape != (T, 2):
        raise ValueError(f"Expected pred_score shape {(T, 2)}, got {conf.shape}")

    K = np.asarray(K_l, dtype=np.float64)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (T, 3, 3))
    if K.shape != (T, 3, 3) or not np.isfinite(K).all():
        raise ValueError(f"Expected finite left camera intrinsics of shape {(T, 3, 3)} or (3, 3), got {K.shape}")

    mask = mask & np.isfinite(g).all(axis=-1)
    present_gt = mask.sum(axis=-1) >= 3
    present_pred = np.isfinite(conf) & (conf >= float(pres_thr)) & np.isfinite(p).all(axis=(-2, -1))

    a, b = compute_hand_bboxes_2d(np.nan_to_num(p), mask, K)
    c, d = compute_hand_bboxes_2d(np.nan_to_num(g), mask, K)
    inter = np.maximum(0.0, np.minimum(b, d) - np.maximum(a, c)).prod(axis=-1)
    union = (b - a).prod(axis=-1) + (d - c).prod(axis=-1) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
    tp = present_gt & present_pred & (iou > float(iou_thr))

    valid = mask & tp[..., None]
    diff = np.where(valid[..., None], p - g, 0.0)
    err_mm = 1000.0 * np.linalg.norm(diff, axis=-1)

    rr_ok = valid[:, :, 1:] & valid[:, :, :1]
    rr_mm = 1000.0 * np.linalg.norm(diff[:, :, 1:] - diff[:, :, :1], axis=-1)
    root_ok = valid[:, :, 0]
    root_z_mm = np.abs(diff[:, :, 0, 2]) * 1000.0

    miss_mm = 1000.0 * np.linalg.norm(np.where(mask[..., None], g - MISS_REF_POS_M, 0.0), axis=-1)
    pen_hand = np.where(tp, err_mm.sum(axis=-1), miss_mm.sum(axis=-1)) / np.maximum(mask.sum(axis=-1), 1)

    pa_vals = []
    for f_i, s_i in np.argwhere(tp & (mask.sum(axis=-1) >= 5)):
        m_fs = mask[f_i, s_i]
        aligned = procrustes_align_single(p[f_i, s_i, m_fs], g[f_i, s_i, m_fs])
        pa_vals.append(float(1000.0 * np.linalg.norm(aligned - g[f_i, s_i, m_fs], axis=-1).mean()))

    tip_mask = valid[:, :, TIP_INDICES]
    tip_err_mm = err_mm[:, :, TIP_INDICES]

    p_safe = np.where(valid[..., None], p, np.array([0.0, 0.0, 1.0]))
    g_safe = np.where(valid[..., None], g, np.array([0.0, 0.0, 1.0]))
    pu = (p_safe[..., :2] / np.maximum(p_safe[..., 2:3], 1e-3)) * K[:, None, None, [0, 1], [0, 1]] + K[:, None, None, :2, 2]
    gu = (g_safe[..., :2] / np.maximum(g_safe[..., 2:3], 1e-3)) * K[:, None, None, [0, 1], [0, 1]] + K[:, None, None, :2, 2]
    epe_px = np.linalg.norm(pu - gu, axis=-1)

    jit_sum, tip_jit_sum, jit_count = _jitter_stats(p, present_pred, timestamp_ns)

    return Counter(
        frames=int(T),
        gt=int(present_gt.sum()),
        pred=int(present_pred.sum()),
        tp=int(tp.sum()),
        joints=int(valid.sum()),
        rr_joints=int(rr_ok.sum()),
        roots=int(root_ok.sum()),
        pa_hands=int(len(pa_vals)),
        tip_joints=int(tip_mask.sum()),
        jit_count=int(jit_count),
        abs_sum=float(err_mm[valid].sum()),
        rr_sum=float(rr_mm[rr_ok].sum()),
        pen_sum=float(pen_hand[present_gt].sum()),
        z_sum=float(root_z_mm[root_ok].sum()),
        pa_sum=float(sum(pa_vals)),
        tip_sum=float(tip_err_mm[tip_mask].sum()),
        epe_sum=float(epe_px[valid].sum()),
        jit_sum=float(jit_sum),
        tip_jit_sum=float(tip_jit_sum),
        tip_jit_count=int(jit_count),
    )


def summarize_stats(stats: Mapping[str, float], n_clips: Optional[int] = None) -> Dict[str, Optional[float]]:
    """Convert pooled additive sufficient statistics into final benchmark metrics."""
    def _ratio(num_key: str, den_key: str) -> Optional[float]:
        den = stats.get(den_key, 0)
        return float(stats.get(num_key, 0.0) / den) if den else None

    gt = int(stats.get("gt", 0))
    pred = int(stats.get("pred", 0))
    tp = int(stats.get("tp", 0))
    out: Dict[str, Optional[float]] = {
        "frames": int(stats.get("frames", 0)),
        "gt_hands": gt,
        "pred_hands": pred,
        "tp_hands": tp,
        "fp_hands": pred - tp,
        "fn_hands": gt - tp,
        "f1_pct": float(200.0 * tp / max(1, gt + pred)),
        "recall_pct": float(100.0 * tp / max(1, gt)),
        "precision_pct": float(100.0 * tp / max(1, pred)),
        "abs_mpjpe_mm": _ratio("abs_sum", "joints"),
        "abs_p_mm": _ratio("pen_sum", "gt"),
        "rr_mpjpe_mm": _ratio("rr_sum", "rr_joints"),
        "pa_mpjpe_mm": _ratio("pa_sum", "pa_hands"),
        "root_z_mae_mm": _ratio("z_sum", "roots"),
        "tip_abs_mm": _ratio("tip_sum", "tip_joints"),
        "epe_2d_px": _ratio("epe_sum", "joints"),
        "jitter_mm": _ratio("jit_sum", "jit_count"),
        "tip_jitter_mm": _ratio("tip_jit_sum", "tip_jit_count"),
    }
    if n_clips is not None:
        out = {"n_clips": int(n_clips), **out}
    return out


def score_clip(
    pred_joints: np.ndarray,
    gt_joints: np.ndarray,
    gt_valid: np.ndarray,
    pred_score: np.ndarray,
    K_l: np.ndarray,
    pres_thr: float = 0.5,
    iou_thr: float = 0.05,
    timestamp_ns: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Score a single clip and return human-readable benchmark metrics."""
    return summarize_stats(
        score_clip_stats(
            pred_joints, gt_joints, gt_valid, pred_score, K_l,
            pres_thr=pres_thr, iou_thr=iou_thr, timestamp_ns=timestamp_ns,
        )
    )
