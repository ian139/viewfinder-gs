"""Zero-leakage 3DGS reconstruction visibility features for candidate viewpoints.

All signals are computed strictly from the currently reconstructed active Gaussians
(positions + opacities) and the already-captured camera poses. Held-out eval views
and uncaptured target RGB images are NEVER accessed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from viewfinder_gs.core.scene import SceneBundle

RECON_FEATURE_DIM: int = 4

# Column indices within the 4-dim reconstruction feature block
RECON_FRUSTUM_DENSITY: int = 0
RECON_LOW_OPACITY_RATIO: int = 1
RECON_NOVEL_SURFACE_VIS: int = 2
RECON_EMPTY_GRID_RATIO: int = 3


def compute_candidate_visibility_features(
    scene: SceneBundle,
    candidate_indices: Sequence[int],
    captured_cam_indices: Sequence[int],
    gaussian_means: np.ndarray,
    gaussian_opacities: np.ndarray,
    *,
    grid_size: int = 8,
    z_near: float = 0.01,
    min_visible_alpha: float = 0.05,
    uncertain_high_alpha: float = 0.70,
    max_points: int = 4096,
) -> np.ndarray:
    """Compute `(N_cand, 4)` float32 reconstruction-state features in `[0, 1]`.

    Columns:
      0 (`frustum_density`): fraction of active visible Gaussians projecting into the
          candidate frustum.
      1 (`low_opacity_ratio`): fraction of projected Gaussians in the candidate frustum
          with mid/uncertain opacity (`min_visible_alpha < alpha < uncertain_high_alpha`),
          highlighting under-converged or semi-transparent regions.
      2 (`novel_surface_visibility`): mean viewing-angle novelty (in `[0, 1]`) of Gaussians
          projected into the candidate frustum relative to already-captured cameras
          (`1.0` for surfaces never seen by any captured camera or seen from opposite side).
      3 (`empty_grid_ratio`): fraction of an `grid_size x grid_size` image grid with sparse
          Gaussian projections, highlighting holes/under-covered image regions.

    Strictly zero-leakage: only uses `scene.colmap.images[idx].camera` poses/intrinsics
    for `candidate_indices` and `captured_cam_indices`, plus the current Gaussian cloud.
    """
    cand_list = [int(i) for i in candidate_indices]
    n_cand = len(cand_list)
    if n_cand == 0:
        return np.zeros((0, RECON_FEATURE_DIM), dtype=np.float32)

    means = np.asarray(gaussian_means, dtype=np.float32)
    opacities = np.asarray(gaussian_opacities, dtype=np.float32).reshape(-1)
    if means.ndim != 2 or means.shape[1] != 3 or means.shape[0] != opacities.shape[0]:
        raise ValueError(
            f"Expected gaussian_means (M, 3) and gaussian_opacities (M,), "
            f"got {means.shape} and {opacities.shape}."
        )

    # Filter out nearly invisible / pruned splats first.
    vis_mask = np.isfinite(opacities) & np.all(np.isfinite(means), axis=1) & (
        opacities >= min_visible_alpha
    )
    means = means[vis_mask]
    opacities = opacities[vis_mask]

    m_total = means.shape[0]
    if m_total == 0:
        out = np.zeros((n_cand, RECON_FEATURE_DIM), dtype=np.float32)
        out[:, RECON_NOVEL_SURFACE_VIS] = 1.0
        out[:, RECON_EMPTY_GRID_RATIO] = 1.0
        return out

    # Deterministic stride subsample if larger than max_points to guarantee < 15ms latency.
    if m_total > max_points:
        sub_idx = np.linspace(0, m_total - 1, max_points, dtype=np.int64)
        means = means[sub_idx]
        opacities = opacities[sub_idx]
        m_total = means.shape[0]

    # Homogeneous world coordinates (4, M) for single-GEMM projection across all candidates.
    pts_h = np.empty((4, m_total), dtype=np.float32)
    pts_h[:3, :] = means.T
    pts_h[3, :] = 1.0

    # Assemble candidate projection-view matrices (N, 4, 4) and view Z rows (N, 4).
    pv_mats = np.empty((n_cand, 4, 4), dtype=np.float32)
    view_z = np.empty((n_cand, 4), dtype=np.float32)
    for row, cam_idx in enumerate(cand_list):
        cam = scene.colmap.images[cam_idx].camera
        pv_mats[row] = cam.proj_matrix @ cam.view_matrix
        view_z[row] = cam.view_matrix[2, :]

    # Vectorized frustum projection: (N*4, 4) @ (4, M) -> (N, 4, M)
    clip = (pv_mats.reshape(n_cand * 4, 4) @ pts_h).reshape(n_cand, 4, m_total)
    z_cam = view_z @ pts_h  # (N, M)
    w_clip = clip[:, 3, :]

    in_front = (z_cam > z_near) & (np.abs(w_clip) > 1e-6)
    safe_w = np.where(in_front, w_clip, 1.0)
    x_ndc = clip[:, 0, :] / safe_w
    y_ndc = clip[:, 1, :] / safe_w

    in_frustum = in_front & (np.abs(x_ndc) <= 1.0) & (np.abs(y_ndc) <= 1.0)  # (N, M)
    in_frustum_f = in_frustum.astype(np.float32)
    counts = in_frustum_f.sum(axis=1)  # (N,)
    has_splats = counts > 0.0
    safe_counts = np.maximum(counts, 1.0)

    # 1. Frustum density: fraction of active opaque Gaussians projecting into frustum.
    frustum_density = np.clip(counts / float(m_total), 0.0, 1.0)

    # 2. Low-opacity ratio: fraction of projected splats with uncertain opacity.
    is_uncertain = ((opacities > min_visible_alpha) & (opacities < uncertain_high_alpha)).astype(
        np.float32
    )
    uncertain_counts = in_frustum_f @ is_uncertain
    low_opacity_ratio = np.where(has_splats, uncertain_counts / safe_counts, 0.0)
    low_opacity_ratio = np.clip(low_opacity_ratio, 0.0, 1.0)

    # 3. Novel surface visibility: viewing-angle novelty of frustum splats vs captured views.
    cap_list = [int(i) for i in captured_cam_indices]
    cand_look = scene.look_dirs[cand_list].astype(np.float32)  # (N, 3)

    if len(cap_list) == 0:
        novel_surface_vis = np.where(has_splats, 1.0, 0.0).astype(np.float32)
    else:
        n_cap = len(cap_list)
        cap_pv = np.empty((n_cap, 4, 4), dtype=np.float32)
        cap_vz = np.empty((n_cap, 4), dtype=np.float32)
        for row, cam_idx in enumerate(cap_list):
            cam = scene.colmap.images[cam_idx].camera
            cap_pv[row] = cam.proj_matrix @ cam.view_matrix
            cap_vz[row] = cam.view_matrix[2, :]

        cap_clip = (cap_pv.reshape(n_cap * 4, 4) @ pts_h).reshape(n_cap, 4, m_total)
        cap_z = cap_vz @ pts_h
        cap_w = cap_clip[:, 3, :]
        cap_front = (cap_z > z_near) & (np.abs(cap_w) > 1e-6)
        cap_safe_w = np.where(cap_front, cap_w, 1.0)
        cap_x = cap_clip[:, 0, :] / cap_safe_w
        cap_y = cap_clip[:, 1, :] / cap_safe_w
        cap_in_frustum = cap_front & (np.abs(cap_x) <= 1.0) & (np.abs(cap_y) <= 1.0)  # (K, M)

        cap_centers = scene.camera_centers[cap_list].astype(np.float32)  # (K, 3)
        # Unit rays from each captured camera center to each Gaussian: (K, M, 3)
        rays = means[None, :, :] - cap_centers[:, None, :]
        ray_norms = np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-6)
        unit_rays = rays / ray_norms

        # Mean captured viewing ray per Gaussian over captured cameras that saw it.
        cap_mask_f = cap_in_frustum.astype(np.float32)[:, :, None]  # (K, M, 1)
        ray_sum = (unit_rays * cap_mask_f).sum(axis=0)  # (M, 3)
        seen_count = cap_in_frustum.sum(axis=0)  # (M,)
        seen_mask = seen_count > 0  # (M,)

        ray_sum_norm = np.linalg.norm(ray_sum, axis=-1, keepdims=True)
        mean_cap_ray = np.where(
            (ray_sum_norm > 1e-6) & seen_mask[:, None],
            ray_sum / np.maximum(ray_sum_norm, 1e-6),
            0.0,
        ).astype(np.float32)  # (M, 3)

        # Viewing-angle novelty per (candidate i, splat m):
        #   unseen splat -> 1.0
        #   seen splat   -> 0.5 * (1 - dot(cand_look[i], mean_cap_ray[m])) in [0, 1]
        # Notice: for seen splats, sum_m in_frustum[i, m] * 0.5 * (1 - dot(u_i, v_m))
        #   = 0.5 * seen_in_frust[i] - 0.5 * dot(u_i, sum_m in_frustum[i, m] * v_m)
        # This avoids allocating an extra (N, M) matrix and computes exact novelty in O(N*M)!
        seen_f = seen_mask.astype(np.float32)
        unseen_f = 1.0 - seen_f
        unseen_in_frust = in_frustum_f @ unseen_f  # (N,)
        seen_in_frust = in_frustum_f @ seen_f  # (N,)
        # (N, M) @ (M, 3) -> (N, 3): sum of mean_cap_ray for seen splats in each frustum
        frust_ray_sum = in_frustum_f @ mean_cap_ray  # (N, 3)
        dot_sum = np.sum(cand_look * frust_ray_sum, axis=1)  # (N,)
        # Clamp dot_sum within [-seen_in_frust, seen_in_frust] for numerical safety.
        dot_sum = np.clip(dot_sum, -seen_in_frust, seen_in_frust)
        novelty_sum = unseen_in_frust + 0.5 * (seen_in_frust - dot_sum)
        novel_surface_vis = np.where(has_splats, novelty_sum / safe_counts, 0.0)
        novel_surface_vis = np.clip(novel_surface_vis, 0.0, 1.0).astype(np.float32)

    # 4. Empty grid ratio: fraction of grid_size x grid_size image cells with sparse splats.
    n_cells = grid_size * grid_size
    valid_rows, valid_cols = np.nonzero(in_frustum)
    if valid_rows.size > 0:
        gx = np.clip(
            ((x_ndc[valid_rows, valid_cols] + 1.0) * 0.5 * grid_size).astype(np.int32),
            0,
            grid_size - 1,
        )
        gy = np.clip(
            ((y_ndc[valid_rows, valid_cols] + 1.0) * 0.5 * grid_size).astype(np.int32),
            0,
            grid_size - 1,
        )
        flat_cells = valid_rows * n_cells + (gy * grid_size + gx)
        grid_counts = np.bincount(flat_cells, minlength=n_cand * n_cells).reshape(n_cand, n_cells)
        sparse_thresh = 1 if m_total >= 256 else 0
        empty_grid_ratio = np.mean(grid_counts <= sparse_thresh, axis=1).astype(np.float32)
    else:
        empty_grid_ratio = np.ones(n_cand, dtype=np.float32)

    out = np.stack(
        [frustum_density, low_opacity_ratio, novel_surface_vis, empty_grid_ratio],
        axis=1,
    ).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
