"""
Grasp Wrench Space (GWS) boundary estimation under L∞ (Minkowski sum).

Implements the PCF contact model and differentiable support mapping from:
  Chen et al., Task-Oriented Dexterous Hand Pose Synthesis (TaskDexGrasp, IROS 2024)
  https://github.com/JYChen18/TaskDexGrasp (main.py TDGEnergy.GWS)
"""

from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def _one_axis_to_three_axes(axis_0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal contact frame (n, t1, t2) from inward normal."""
    shape = axis_0.shape
    flat = axis_0.reshape(-1, 3)
    out0, out1, out2 = [], [], []
    base1 = np.array([0.0, 1.0, 0.0])
    base2 = np.array([0.0, 0.0, 1.0])
    for a in flat:
        a = _normalize(a[None])[0]
        b1 = base2 if abs(np.dot(a, base1)) > 0.99 else base1
        b1 = b1 - np.dot(b1, a) * a
        b1 = _normalize(b1[None])[0]
        b1 = b1 - np.dot(b1, a) * a
        b1 = _normalize(b1[None])[0]
        b2 = np.cross(a, b1)
        out0.append(a)
        out1.append(b1)
        out2.append(b2)
    o0 = np.stack(out0).reshape(shape)
    o1 = np.stack(out1).reshape(shape)
    o2 = np.stack(out2).reshape(shape)
    return o0, o1, o2


def construct_grasp_matrix(
    pos: np.ndarray,
    normal: np.ndarray,
    obj_center: np.ndarray,
    obj_scale: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build grasp matrix G (6×3) per contact in the object frame.

    pos: (m, 3) contact points (normalized relative to center / scale)
    normal: (m, 3) inward-pointing unit normals
    """
    m = pos.shape[0]
    center = np.asarray(obj_center, dtype=np.float64).reshape(1, 3)
    scale = float(obj_scale)
    rel = (pos - center) / max(scale, 1e-8)

    n0, n1, n2 = _one_axis_to_three_axes(normal)
    G = np.zeros((m, 6, 3), dtype=np.float64)
    for i in range(m):
        a0, a1, a2 = n0[i], n1[i], n2[i]
        p = rel[i]
        G[i, :, :] = np.column_stack(
            [
                np.concatenate([a0, np.cross(p, a0)]),
                np.concatenate([a1, np.cross(p, a1)]),
                np.concatenate([a2, np.cross(p, a2)]),
            ]
        )
    contact_frame = np.stack([n0, n1, n2], axis=-1)
    return G, contact_frame


def _argmin_on_friction_cone(
    direction_F: np.ndarray,
    mu: float,
) -> np.ndarray:
    """
    Approximate s_F(u) on unit-height friction cone (PCF, L∞), Eq. (7) in paper.
    direction_F: (..., 3) = G^T u
    """
    c = np.array([1.0, 0.0, 0.0])
    bottom_angle = np.arctan(mu)

    proj = (direction_F * c).sum(axis=-1, keepdims=True)
    perp = direction_F - proj * c
    angles = np.arccos(np.clip(proj, -1.0, 1.0))
    perp_norm = np.linalg.norm(perp, axis=-1, keepdims=True)

    region1 = angles <= bottom_angle
    region2 = (angles > bottom_angle) & (angles <= np.pi / 2.0)
    region3 = angles > np.pi / 2.0

    help3 = perp_norm / np.maximum(perp_norm - 2.0 * mu * np.minimum(proj, 0.0), 1e-8)
    help2 = c + mu * _normalize(perp)

    r1 = c + perp / np.maximum(proj, np.cos(bottom_angle) / 2.0)
    argmin = (
        region1 * r1
        + region2 * help2
        + region3 * (help3 * help2)
    )
    return argmin


def estimate_density(normal: np.ndarray) -> np.ndarray:
    """Per-contact density weighting (TaskDexGrasp)."""
    cos_theta = normal @ normal.T
    cos_theta = np.clip(cos_theta, 0.0, None)
    density = 1.0 / np.maximum(cos_theta.sum(axis=-1), 1e-4)
    return density


def gws_support_point(
    G: np.ndarray,
    normal: np.ndarray,
    u: np.ndarray,
    mu: float,
    enable_density: bool = False,
) -> np.ndarray:
    """
    s_Wg(u) = sum_i G_i s_Fi(G_i^T u)  (Eq. 5).

    G: (m, 6, 3), normal: (m, 3), u: (6,)
    Returns w: (6,)
    """
    m = G.shape[0]
    u = _normalize(u.reshape(1, 6))[0]
    w_per = np.zeros((m, 6), dtype=np.float64)
    c_dir = np.array([1.0, 0.0, 0.0])

    for i in range(m):
        gt_u = G[i].T @ u  # (3,)
        direction_F = _normalize(gt_u.reshape(1, 3))[0]
        f_star = _argmin_on_friction_cone(direction_F.reshape(1, 3), mu)[0]
        w_per[i] = G[i] @ f_star

    if enable_density and m > 0:
        d = estimate_density(normal)
        return (w_per * d[:, None]).sum(axis=0)
    return w_per.sum(axis=0)


def sample_gws_boundary(
    pos: np.ndarray,
    normal: np.ndarray,
    obj_center: np.ndarray,
    obj_scale: float,
    mu: float = 0.2,
    num_directions: int = 512,
    enable_density: bool = False,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample points on the Grasp Wrench Boundary ∂W_g.

    Returns
    -------
    directions : (K, 6) unit directions on S^5
    boundary_wrenches : (K, 6) s_Wg(u_k)
    """
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((num_directions, 6))
    dirs = _normalize(dirs)

    G, _ = construct_grasp_matrix(pos, normal, obj_center, obj_scale, mu)
    boundary = np.zeros((num_directions, 6), dtype=np.float64)
    for k in range(num_directions):
        boundary[k] = gws_support_point(G, normal, dirs[k], mu, enable_density)
    return dirs, boundary


def normalize_contacts(
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Contact position normalization (paper Sec. IV-A): p' = (p - p̄) / d.
    """
    p_bar = positions.mean(axis=0)
    centered = positions - p_bar
    d = np.sqrt((centered**2).sum(axis=-1).mean())
    d = max(float(d), 1e-6)
    return centered / d, p_bar, d
