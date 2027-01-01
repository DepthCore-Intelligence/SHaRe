"""778-vertex MANO triangle mesh overlay renderer for SHaRe.

Renders Lambertian-shaded 778-vertex MANO triangle meshes overlaid on rectified RGB:
  - Left hand  (slot 0): Blue   `RGB(35, 125, 255)` / `BGR(255, 125, 35)`
  - Right hand (slot 1): Orange `RGB(255, 155, 35)` / `BGR(35, 155, 255)`
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

LEFT_HAND_BGR: Tuple[int, int, int] = (255, 125, 35)
RIGHT_HAND_BGR: Tuple[int, int, int] = (35, 155, 255)
LEFT_HAND_RGB: Tuple[int, int, int] = (35, 125, 255)
RIGHT_HAND_RGB: Tuple[int, int, int] = (255, 155, 35)


def render_mano_mesh_overlay_rgb(
    rgb_u8: np.ndarray,
    verts_lr: np.ndarray,
    faces_left: np.ndarray,
    faces_right: np.ndarray,
    K: np.ndarray,
    hand_present: Optional[Sequence[bool]] = None,
    alpha: float = 0.72,
    draw_wireframe: bool = True,
) -> np.ndarray:
    """Render Lambertian-shaded 778-vertex MANO triangle meshes overlaid on an RGB uint8 image."""
    H, W = rgb_u8.shape[:2]
    if hand_present is None:
        hand_present = (True, True)
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))

    light_dir = np.array([0.22, -0.36, -0.90], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Camera focal lengths must be positive, got fx={fx}, fy={fy}")

    tri_depths = []
    tri_polys = []
    tri_fills = []
    tri_outlines = []

    sides = (
        (0, faces_left, np.array(LEFT_HAND_RGB, dtype=np.float64)),
        (1, faces_right, np.array(RIGHT_HAND_RGB, dtype=np.float64)),
    )
    for side_idx, faces, base_col in sides:
        if not hand_present[side_idx]:
            continue
        v = np.asarray(verts_lr[side_idx], dtype=np.float64)
        if v.shape != (778, 3) or not np.isfinite(v).all():
            continue
        z = v[:, 2]
        if (z <= 0.03).all():
            continue
        u = fx * (v[:, 0] / np.maximum(z, 0.03)) + cx
        vv = fy * (v[:, 1] / np.maximum(z, 0.03)) + cy
        pts2d = np.stack((u, vv), axis=-1)

        f = np.asarray(faces, dtype=np.int64)
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        z_tri = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        valid_tri = (v0[:, 2] > 0.03) & (v1[:, 2] > 0.03) & (v2[:, 2] > 0.03)

        n = np.cross(v1 - v0, v2 - v0)
        n_norm = np.linalg.norm(n, axis=-1, keepdims=True)
        valid_tri &= n_norm[:, 0] > 1e-10
        n = n / np.maximum(n_norm, 1e-10)
        ndotl = np.abs(np.sum(n * light_dir[None, :], axis=-1))
        shade = np.clip(0.34 + 0.66 * ndotl, 0.28, 1.06)

        p2 = pts2d[f]
        in_view = (
            (p2[:, :, 0].max(axis=1) >= 0)
            & (p2[:, :, 0].min(axis=1) < W)
            & (p2[:, :, 1].max(axis=1) >= 0)
            & (p2[:, :, 1].min(axis=1) < H)
        )
        keep = np.flatnonzero(valid_tri & in_view)
        for idx in keep:
            tri_depths.append(float(z_tri[idx]))
            poly = [
                (float(p2[idx, 0, 0]), float(p2[idx, 0, 1])),
                (float(p2[idx, 1, 0]), float(p2[idx, 1, 1])),
                (float(p2[idx, 2, 0]), float(p2[idx, 2, 1])),
            ]
            tri_polys.append(poly)
            fill = np.clip(base_col * shade[idx], 0, 255).astype(np.uint8)
            edge = np.clip(base_col * min(shade[idx] * 0.78, 0.85), 0, 255).astype(np.uint8)
            tri_fills.append((int(fill[0]), int(fill[1]), int(fill[2])))
            tri_outlines.append((int(edge[0]), int(edge[1]), int(edge[2])))

    if not tri_depths:
        return rgb_u8.copy()

    order = np.argsort(tri_depths)[::-1]
    overlay_img = Image.fromarray(rgb_u8.copy())
    mask_img = Image.new("L", (W, H), 0)
    draw_ov = ImageDraw.Draw(overlay_img)
    draw_mk = ImageDraw.Draw(mask_img)

    for k in order:
        outline = tri_outlines[k] if draw_wireframe else None
        draw_ov.polygon(tri_polys[k], fill=tri_fills[k], outline=outline)
        draw_mk.polygon(tri_polys[k], fill=255)

    ov_np = np.asarray(overlay_img, dtype=np.float32)
    base_np = np.asarray(rgb_u8, dtype=np.float32)
    mask_np = (np.asarray(mask_img, dtype=np.float32) > 0.0)[..., None]
    blended = np.where(mask_np, alpha_clamped * ov_np + (1.0 - alpha_clamped) * base_np, base_np)
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_mano_mesh_overlay_bgr(
    bgr_u8: np.ndarray,
    verts_lr: np.ndarray,
    faces_left: np.ndarray,
    faces_right: np.ndarray,
    K: np.ndarray,
    hand_present: Optional[Sequence[bool]] = None,
    alpha: float = 0.72,
    draw_wireframe: bool = True,
) -> np.ndarray:
    """OpenCV BGR convenience wrapper around `render_mano_mesh_overlay_rgb`."""
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    ov_rgb = render_mano_mesh_overlay_rgb(
        rgb_u8=rgb,
        verts_lr=verts_lr,
        faces_left=faces_left,
        faces_right=faces_right,
        K=K,
        hand_present=hand_present,
        alpha=alpha,
        draw_wireframe=draw_wireframe,
    )
    return cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR)


def write_overlay_video(
    frames_rgb: np.ndarray,
    verts_seq: np.ndarray,
    valid_seq: np.ndarray,
    K_seq: np.ndarray,
    faces_left: np.ndarray,
    faces_right: np.ndarray,
    out_path: str | Path,
    fps: float = 30.0,
    alpha: float = 0.72,
    draw_wireframe: bool = True,
) -> Path:
    """Render a video sequence of 778-vertex MANO mesh overlays to an `.mp4` file."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    N, H, W, _ = frames_rgb.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_p), fourcc, float(fps), (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_p}")
    try:
        for i in range(N):
            K_i = K_seq[i] if K_seq.ndim == 3 else K_seq
            ov_rgb = render_mano_mesh_overlay_rgb(
                rgb_u8=frames_rgb[i],
                verts_lr=verts_seq[i],
                faces_left=faces_left,
                faces_right=faces_right,
                K=K_i,
                hand_present=valid_seq[i],
                alpha=alpha,
                draw_wireframe=draw_wireframe,
            )
            writer.write(cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return out_p
