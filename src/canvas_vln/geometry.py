from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def camera_intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    focal = width / (2.0 * np.tan(np.deg2rad(hfov_deg) / 2.0))
    return np.array(
        [
            [focal, 0.0, (width - 1.0) / 2.0],
            [0.0, focal, (height - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def habitat_pose_to_T_wc(
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    axis_align: np.ndarray,
) -> np.ndarray:
    T_habitat = np.eye(4, dtype=np.float64)
    T_habitat[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    T_habitat[:3, 3] = position
    return T_habitat @ axis_align


def world_to_camera(points_w: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
    points_h = np.concatenate(
        [np.asarray(points_w, dtype=np.float64), np.ones((len(points_w), 1))],
        axis=1,
    )
    return (np.linalg.inv(T_wc) @ points_h.T).T[:, :3]


def project_world_points(
    points_w: np.ndarray,
    T_wc: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points_c = world_to_camera(points_w, T_wc)
    z = points_c[:, 2]
    projected = (K @ points_c.T).T
    uv = np.full((len(points_w), 2), np.inf, dtype=np.float64)
    nonzero = z != 0.0
    uv[nonzero] = projected[nonzero, :2] / projected[nonzero, 2:3]
    return uv, z


def visibility_mask(
    uv: np.ndarray,
    z: np.ndarray,
    depth_m: np.ndarray,
    margin_px: int,
    depth_tol_m: float,
) -> np.ndarray:
    height, width = depth_m.shape
    finite = np.isfinite(uv).all(axis=1)
    u = np.zeros(len(uv), dtype=np.int64)
    v = np.zeros(len(uv), dtype=np.int64)
    u[finite] = np.rint(uv[finite, 0]).astype(np.int64)
    v[finite] = np.rint(uv[finite, 1]).astype(np.int64)
    inside = (
        (z > 0.0)
        & finite
        & (u >= margin_px)
        & (u < width - margin_px)
        & (v >= margin_px)
        & (v < height - margin_px)
    )
    visible = np.zeros(len(uv), dtype=bool)
    valid_indices = np.flatnonzero(inside)
    observed_depth = depth_m[v[valid_indices], u[valid_indices]]
    visible[valid_indices] = (
        (observed_depth > 0.0)
        & (np.abs(observed_depth - z[valid_indices]) <= depth_tol_m)
    )
    return visible


def sample_by_translation(
    positions_w: np.ndarray,
    spacing_m: float,
    start_index: int = 0,
) -> np.ndarray:
    positions = np.asarray(positions_w, dtype=np.float64)[start_index:]
    if len(positions) < 2:
        return np.empty(0, dtype=np.int64)
    cumulative = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    )
    targets = np.arange(spacing_m, cumulative[-1] + 1e-9, spacing_m)
    indices = np.searchsorted(cumulative, targets, side="left")
    indices = np.minimum(indices, len(cumulative) - 1) + start_index
    return np.unique(indices)


def signed_yaw_delta_deg(prev_deg: float, curr_deg: float) -> float:
    return (curr_deg - prev_deg + 180.0) % 360.0 - 180.0


def pixel_to_world(
    uv: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
) -> np.ndarray:
    pixels = np.rint(uv).astype(np.int64)
    depth = depth_m[pixels[:, 1], pixels[:, 0]]
    rays = np.concatenate(
        [uv.astype(np.float64), np.ones((len(uv), 1), dtype=np.float64)],
        axis=1,
    )
    points_c = (np.linalg.inv(K) @ rays.T).T * depth[:, None]
    points_h = np.concatenate([points_c, np.ones((len(points_c), 1))], axis=1)
    return (T_wc @ points_h.T).T[:, :3]
