"""Observation feature layout and builders shared by ViewfinderEnv, baselines, and LiveAdapter."""

from __future__ import annotations

import numpy as np

CANDIDATE_FEATURE_DIM: int = 10
RECON_FEATURE_DIM: int = 4
CANDIDATE_FEATURE_DIM_RECON: int = CANDIDATE_FEATURE_DIM + RECON_FEATURE_DIM
GLOBAL_STATE_DIM: int = 6

# Candidate feature column indices
FEAT_POS_SLICE = slice(0, 3)
FEAT_LOOK_SLICE = slice(3, 6)
FEAT_CAPTURED: int = 6
FEAT_MIN_DIST: int = 7
FEAT_MIN_ANGULAR_SEP: int = 8
FEAT_DIST_FROM_LAST: int = 9
# Optional 3DGS reconstruction visibility feature columns (when include_recon_features=True)
FEAT_FRUSTUM_DENSITY: int = 10
FEAT_LOW_OPACITY_RATIO: int = 11
FEAT_NOVEL_SURFACE_VIS: int = 12
FEAT_EMPTY_GRID_RATIO: int = 13
FEAT_RECON_SLICE = slice(10, 14)

# Global state indices
GLOBAL_STEP_FRACTION: int = 0
GLOBAL_PSNR_NORM: int = 1
GLOBAL_SSIM: int = 2
GLOBAL_LAST_DELTA_PSNR_NORM: int = 3
GLOBAL_GAUSSIANS_NORM: int = 4
GLOBAL_CUMULATIVE_TRAVEL_NORM: int = 5


def compute_candidate_features(
    normalized_positions: np.ndarray,
    look_dirs: np.ndarray,
    captured_mask: np.ndarray,
    *,
    captured_positions_norm: np.ndarray | None = None,
    captured_look_dirs: np.ndarray | None = None,
    last_position_norm: np.ndarray | None = None,
    pairwise_dist_norm: np.ndarray | None = None,
    pairwise_angle_norm: np.ndarray | None = None,
    last_candidate_idx: int | None = None,
    recon_features: np.ndarray | None = None,
) -> np.ndarray:
    """Build the `(N, 10)` (or `(N, 14)` with `recon_features`) float32 matrix.

    Supports both:
    - Fast indexed mode (used by `ViewfinderEnv` with precomputed candidate pairwise matrices), and
    - General pose mode (used by `LiveAdapter` with arbitrary captured/current camera poses).
    """
    pos = np.asarray(normalized_positions, dtype=np.float32)
    dirs = np.asarray(look_dirs, dtype=np.float32)
    cap_mask = np.asarray(captured_mask, dtype=bool)
    n = pos.shape[0]

    features = np.zeros((n, CANDIDATE_FEATURE_DIM), dtype=np.float32)
    features[:, FEAT_POS_SLICE] = pos
    features[:, FEAT_LOOK_SLICE] = dirs
    features[:, FEAT_CAPTURED] = cap_mask.astype(np.float32)

    if pairwise_dist_norm is not None and pairwise_angle_norm is not None:
        captured_indices = np.flatnonzero(cap_mask)
        if captured_indices.size > 0:
            features[:, FEAT_MIN_DIST] = np.min(
                pairwise_dist_norm[:, captured_indices], axis=1
            ).astype(np.float32)
            features[:, FEAT_MIN_ANGULAR_SEP] = np.min(
                pairwise_angle_norm[:, captured_indices], axis=1
            ).astype(np.float32)
        else:
            features[:, FEAT_MIN_DIST] = 1.0
            features[:, FEAT_MIN_ANGULAR_SEP] = 1.0

        if last_candidate_idx is not None:
            features[:, FEAT_DIST_FROM_LAST] = pairwise_dist_norm[:, last_candidate_idx].astype(
                np.float32
            )
        elif last_position_norm is not None:
            last_p = np.asarray(last_position_norm, dtype=np.float32).reshape(1, 3)
            features[:, FEAT_DIST_FROM_LAST] = np.linalg.norm(pos - last_p, axis=1).astype(
                np.float32
            )
        else:
            features[:, FEAT_DIST_FROM_LAST] = 0.0
    else:
        if captured_positions_norm is None:
            cap_pos = pos[cap_mask]
        else:
            cap_pos = np.asarray(captured_positions_norm, dtype=np.float32).reshape(-1, 3)

        if captured_look_dirs is None:
            cap_dirs = dirs[cap_mask]
        else:
            cap_dirs = np.asarray(captured_look_dirs, dtype=np.float32).reshape(-1, 3)

        if cap_pos.shape[0] > 0:
            diffs = pos[:, None, :] - cap_pos[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            features[:, FEAT_MIN_DIST] = np.min(dists, axis=1).astype(np.float32)
        else:
            features[:, FEAT_MIN_DIST] = 1.0

        if cap_dirs.shape[0] > 0:
            # Normalize defensively in case caller provides near-unit vectors.
            dirs_norm = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            cap_dirs_norm = cap_dirs / np.maximum(
                np.linalg.norm(cap_dirs, axis=1, keepdims=True), 1e-8
            )
            dots = np.clip(dirs_norm @ cap_dirs_norm.T, -1.0, 1.0)
            angles_norm = np.arccos(dots) / np.pi
            features[:, FEAT_MIN_ANGULAR_SEP] = np.min(angles_norm, axis=1).astype(np.float32)
        else:
            features[:, FEAT_MIN_ANGULAR_SEP] = 1.0

        if last_position_norm is not None:
            last_p = np.asarray(last_position_norm, dtype=np.float32).reshape(1, 3)
            features[:, FEAT_DIST_FROM_LAST] = np.linalg.norm(pos - last_p, axis=1).astype(
                np.float32
            )
        elif last_candidate_idx is not None:
            last_p = pos[last_candidate_idx : last_candidate_idx + 1]
            features[:, FEAT_DIST_FROM_LAST] = np.linalg.norm(pos - last_p, axis=1).astype(
                np.float32
            )
        else:
            features[:, FEAT_DIST_FROM_LAST] = 0.0

    if recon_features is not None:
        recon = np.asarray(recon_features, dtype=np.float32)
        if recon.shape != (n, RECON_FEATURE_DIM):
            raise ValueError(
                f"Expected recon_features shape {(n, RECON_FEATURE_DIM)}, got {recon.shape}."
            )
        return np.concatenate([features, recon], axis=1).astype(np.float32)

    return features


def build_global_state(
    *,
    step_count: int,
    budget: int,
    current_psnr: float,
    current_ssim: float,
    last_delta_psnr: float,
    n_gaussians: int,
    max_splats: int,
    cumulative_travel_norm: float,
) -> np.ndarray:
    """Build the `(6,)` float32 `global_state` vector."""
    step_fraction = float(step_count) / float(max(budget, 1))
    psnr_norm = float(current_psnr) / 40.0
    ssim_val = float(current_ssim)
    delta_psnr_norm = float(last_delta_psnr) / 10.0
    gaussians_norm = float(n_gaussians) / float(max(max_splats, 1))
    travel_norm = float(cumulative_travel_norm)

    return np.array(
        [
            step_fraction,
            psnr_norm,
            ssim_val,
            delta_psnr_norm,
            gaussians_norm,
            travel_norm,
        ],
        dtype=np.float32,
    )


def build_observation(
    *,
    candidate_features: np.ndarray,
    global_state: np.ndarray,
    action_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble the standard `ViewfinderEnv` Dict observation."""
    return {
        "candidate_features": np.asarray(candidate_features, dtype=np.float32),
        "global_state": np.asarray(global_state, dtype=np.float32),
        "action_mask": np.asarray(action_mask, dtype=np.int8),
    }
