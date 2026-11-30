"""Zero-leakage candidate render probing and self-supervised render-quality statistics.

Renders a diverse, high-uncertainty subset of uncaptured candidate viewpoints from
the CURRENT 3DGS reconstruction (`trainer.render_view(cam_idx)`) and computes
4 self-supervised pixel-space quality indicators strictly from those rendered
pixels. Never accesses held-out eval cameras or ground-truth target RGB images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from viewfinder_gs.core.scene import SceneBundle
from viewfinder_gs.core.trainer import GSTrainer

VISUAL_STAT_DIM: int = 4
VISUAL_STAT_BLUR: int = 0
VISUAL_STAT_GRAY_HOLE: int = 1
VISUAL_STAT_LOCAL_VAR_INV: int = 2
VISUAL_STAT_EDGE_SPARSITY: int = 3

# Candidate feature indices (mirrors viewfinder_gs.env.features without circular import)
_FEAT_POS_SLICE = slice(0, 3)
_FEAT_MIN_DIST = 7
_FEAT_MIN_ANGULAR_SEP = 8
_FEAT_LOW_OPACITY_RATIO = 11
_FEAT_NOVEL_SURFACE_VIS = 12
_FEAT_EMPTY_GRID_RATIO = 13
_RECON_MIN_DIM = 14


@dataclass(frozen=True)
class VisualProbeResult:
    """Output of `probe_candidate_renders`.

    Attributes:
        probe_indices: `(K,)` int64 local candidate indices in `0..N-1`, padded
            with `-1` if fewer than `K` uncaptured candidates exist.
        probe_images: `(K, 3, H, W)` float32 downsampled sRGB renders in `[0, 1]`
            (zeros for any `-1`-padded slots).
        probe_stats: `(N, 4)` float32 self-supervised render-quality stats per
            candidate (zeros for unprobed candidates).
        probe_mask: `(N,)` bool indicating which candidates were probed.
    """

    probe_indices: np.ndarray
    probe_images: np.ndarray
    probe_stats: np.ndarray
    probe_mask: np.ndarray


def _norm01(vals: np.ndarray) -> np.ndarray:
    vmax = float(np.max(vals)) if vals.size > 0 else 0.0
    if vmax > 1e-8:
        return (vals / (vmax + 1e-8)).astype(np.float32)
    return np.zeros_like(vals, dtype=np.float32)


def _select_probe_candidates(
    action_mask: np.ndarray,
    candidate_features: np.ndarray,
    probe_k: int,
) -> np.ndarray:
    """Deterministically pick up to `probe_k` diverse, high-uncertainty uncaptured candidates.

    Strictly uses only `action_mask` and existing geometry/visibility `candidate_features`
    (zero target RGB or eval camera access) and is permutation-equivariant with respect
    to candidate ordering.
    """
    mask = np.asarray(action_mask, dtype=bool)
    valid = np.flatnonzero(mask)
    k = int(probe_k)
    if k <= 0 or valid.size == 0:
        return np.empty((0,), dtype=np.int64)

    feats = np.asarray(candidate_features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[0] != mask.shape[0]:
        raise ValueError(
            f"candidate_features shape {feats.shape} incompatible with action_mask shape {mask.shape}."
        )

    pos = feats[valid, _FEAT_POS_SLICE]
    min_dist = _norm01(np.maximum(feats[valid, _FEAT_MIN_DIST], 0.0))
    min_ang = _norm01(np.maximum(feats[valid, _FEAT_MIN_ANGULAR_SEP], 0.0))

    if feats.shape[1] >= _RECON_MIN_DIM:
        novel_vis = _norm01(np.maximum(feats[valid, _FEAT_NOVEL_SURFACE_VIS], 0.0))
        low_alpha = _norm01(np.maximum(feats[valid, _FEAT_LOW_OPACITY_RATIO], 0.0))
        empty_grid = _norm01(np.maximum(feats[valid, _FEAT_EMPTY_GRID_RATIO], 0.0))
        priority = (
            0.25 * min_dist
            + 0.20 * min_ang
            + 0.25 * novel_vis
            + 0.15 * low_alpha
            + 0.15 * empty_grid
        ).astype(np.float32)
    else:
        priority = (0.55 * min_dist + 0.45 * min_ang).astype(np.float32)

    if valid.size <= k:
        order = np.argsort(-priority, kind="mergesort")
        return valid[order].astype(np.int64)

    chosen_local: list[int] = []
    chosen_flags = np.zeros(valid.size, dtype=bool)

    first = int(np.argmax(priority))
    chosen_local.append(first)
    chosen_flags[first] = True
    min_dist_to_sel = np.linalg.norm(pos - pos[first : first + 1], axis=1).astype(np.float32)

    for _ in range(k - 1):
        div = _norm01(min_dist_to_sel)
        score = np.where(chosen_flags, -1e9, 0.55 * priority + 0.45 * div)
        nxt = int(np.argmax(score))
        chosen_local.append(nxt)
        chosen_flags[nxt] = True
        d_new = np.linalg.norm(pos - pos[nxt : nxt + 1], axis=1).astype(np.float32)
        min_dist_to_sel = np.minimum(min_dist_to_sel, d_new)

    return valid[np.asarray(chosen_local, dtype=np.int64)].astype(np.int64)


def _downsample_rgb(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fast anti-aliased numpy downsample of `(H_src, W_src, 3)` float32 RGB to `(height, width, 3)`."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3+) RGB image, got shape {arr.shape}.")
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    h_src, w_src = rgb.shape[0], rgb.shape[1]

    if h_src == height and w_src == width:
        return np.ascontiguousarray(rgb, dtype=np.float32)

    # Bilinear / 2x2 box-averaged sampling across the full image extent
    ys = np.linspace(0.0, max(h_src - 1, 0), height, dtype=np.float32)
    xs = np.linspace(0.0, max(w_src - 1, 0), width, dtype=np.float32)

    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, h_src - 1)
    x1 = np.minimum(x0 + 1, w_src - 1)

    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    top = rgb[y0[:, None], x0[None, :]] * (1.0 - wx) + rgb[y0[:, None], x1[None, :]] * wx
    bot = rgb[y1[:, None], x0[None, :]] * (1.0 - wx) + rgb[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def compute_render_quality_stats(rgb: np.ndarray) -> np.ndarray:
    """Compute 4 self-supervised quality indicators strictly from a rendered `(H, W, 3)` image.

    All 4 stats are bounded in `[0, 1]` and are higher when the render looks poor
    (blurry, gray/black holes, flat smeared splats, or sparse edges):
      0. `blur_score`: inverse normalized Laplacian variance
      1. `gray_hole_ratio`: fraction of near-neutral gray or near-black pixels
      2. `local_variance_inv`: inverse normalized 3x3 local luminance variance
      3. `edge_sparsity`: `1 - tanh(mean_grad / 0.15)`
    """
    arr = np.clip(np.asarray(rgb, dtype=np.float32)[..., :3], 0.0, 1.0)
    h, w = arr.shape[0], arr.shape[1]
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # 1. Blur score: inverse normalized Laplacian variance
    if h >= 3 and w >= 3:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        lap_var = float(np.var(lap))
    else:
        lap_var = 0.0
    blur_score = float(1.0 / (1.0 + lap_var / 0.0025))

    # 2. Gray/black hole ratio (unoptimized random-cloud neutral gray ~0.5 or black background)
    c_max = np.max(arr, axis=-1)
    c_min = np.min(arr, axis=-1)
    chroma = c_max - c_min
    is_near_black = c_max < 0.05
    is_neutral_gray = (np.abs(gray - 0.5) < 0.06) & (chroma < 0.05)
    gray_hole_ratio = float(np.mean(is_near_black | is_neutral_gray))

    # 3. Local texture variance inverse (3x3 box variance of luminance)
    if h >= 3 and w >= 3:
        g2 = gray * gray
        mean_3x3 = (
            gray[:-2, :-2]
            + gray[:-2, 1:-1]
            + gray[:-2, 2:]
            + gray[1:-1, :-2]
            + gray[1:-1, 1:-1]
            + gray[1:-1, 2:]
            + gray[2:, :-2]
            + gray[2:, 1:-1]
            + gray[2:, 2:]
        ) / 9.0
        mean_sq_3x3 = (
            g2[:-2, :-2]
            + g2[:-2, 1:-1]
            + g2[:-2, 2:]
            + g2[1:-1, :-2]
            + g2[1:-1, 1:-1]
            + g2[1:-1, 2:]
            + g2[2:, :-2]
            + g2[2:, 1:-1]
            + g2[2:, 2:]
        ) / 9.0
        local_var = np.maximum(mean_sq_3x3 - mean_3x3 * mean_3x3, 0.0)
        mean_local_var = float(np.mean(local_var))
    else:
        mean_local_var = float(np.var(gray))
    local_variance_inv = float(1.0 / (1.0 + mean_local_var / 0.0025))

    # 4. Edge sparsity: 1 - tanh(mean gradient magnitude / 0.15)
    if h >= 3 and w >= 3:
        gx = gray[1:-1, 2:] - gray[1:-1, :-2]
        gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
        grad_mag = np.sqrt(gx * gx + gy * gy + 1e-12)
        mean_grad = float(np.mean(grad_mag))
    else:
        mean_grad = 0.0
    edge_sparsity = float(np.clip(1.0 - np.tanh(mean_grad / 0.15), 0.0, 1.0))

    return np.array(
        [blur_score, gray_hole_ratio, local_variance_inv, edge_sparsity],
        dtype=np.float32,
    )


def probe_candidate_renders(
    trainer: GSTrainer,
    scene: SceneBundle,
    candidate_indices: Sequence[int],
    action_mask: np.ndarray,
    candidate_features: np.ndarray,
    *,
    probe_k: int = 16,
    height: int = 36,
    width: int = 64,
) -> VisualProbeResult:
    """Render up to `probe_k` uncaptured candidate views from the current 3DGS model.

    Strictly zero-leakage: only invokes `trainer.render_view(cam_idx)` for selected
    candidate cameras and never reads target RGB images or held-out eval cameras.

    Args:
        trainer: Active `IncrementalGSTrainer` or `MockGSTrainer`.
        scene: Scene metadata (used only to verify candidate camera bounds).
        candidate_indices: Sequence of length `N` mapping local action idx -> scene cam idx.
        action_mask: `(N,)` bool/int8 mask where True/1 = uncaptured valid candidate.
        candidate_features: `(N, F)` float32 candidate feature matrix.
        probe_k: Number of candidate render slots `K` to return.
        height: Downsampled probe image height `H`.
        width: Downsampled probe image width `W`.

    Returns:
        `VisualProbeResult` with fixed slot count `K = max(0, int(probe_k))`.
        Unused slots (when fewer than `K` uncaptured candidates remain) have
        `probe_indices[j] == -1` and zeroed `probe_images[j]`.
    """
    del scene  # Kept in signature for API consistency; never accesses targets or eval_indices.
    n_candidates = len(candidate_indices)
    k = max(0, int(probe_k))
    h = max(1, int(height))
    w = max(1, int(width))

    probe_indices = np.full((k,), -1, dtype=np.int64)
    probe_images = np.zeros((k, 3, h, w), dtype=np.float32)
    probe_stats = np.zeros((n_candidates, VISUAL_STAT_DIM), dtype=np.float32)
    probe_mask = np.zeros((n_candidates,), dtype=bool)

    if k == 0 or n_candidates == 0:
        return VisualProbeResult(
            probe_indices=probe_indices,
            probe_images=probe_images,
            probe_stats=probe_stats,
            probe_mask=probe_mask,
        )

    selected_local = _select_probe_candidates(action_mask, candidate_features, k)

    for slot, local_idx in enumerate(selected_local):
        loc = int(local_idx)
        cam_idx = int(candidate_indices[loc])
        rendered = trainer.render_view(cam_idx)
        down = _downsample_rgb(rendered, h, w)
        stats = compute_render_quality_stats(down)

        probe_indices[slot] = loc
        probe_images[slot] = np.transpose(down, (2, 0, 1))
        probe_stats[loc] = stats
        probe_mask[loc] = True

    return VisualProbeResult(
        probe_indices=probe_indices,
        probe_images=probe_images,
        probe_stats=probe_stats,
        probe_mask=probe_mask,
    )
