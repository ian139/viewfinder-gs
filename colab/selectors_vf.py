"""Non-RL view selectors that only use candidate camera poses (no image or SfM leakage)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _pose_features(scene, w_dir: float) -> tuple[np.ndarray, np.ndarray]:
    cand = np.asarray(scene.candidate_indices)
    pos = scene.normalized_positions[cand].astype(np.float64)
    look = scene.look_dirs[cand].astype(np.float64) if hasattr(scene, "look_dirs") else None
    if look is None:
        look = np.asarray(scene.candidate_look_dirs, dtype=np.float64)
    pos = pos / max(np.ptp(pos, axis=0).max(), 1e-9)
    return cand, np.concatenate([pos, w_dir * look], axis=1)


def fps(scene, n: int, seed: int, w_dir: float = 0.5) -> list[int]:
    """Farthest-point sampling in (position, w_dir * view direction) space."""
    cand, feats = _pose_features(scene, w_dir)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(cand)))]
    d = np.linalg.norm(feats - feats[chosen[0]], axis=1)
    while len(chosen) < min(n, len(cand)):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(feats - feats[i], axis=1))
    return [int(cand[i]) for i in chosen]


def kmeans(scene, n: int, seed: int, w_dir: float = 0.5, iters: int = 30) -> list[int]:
    """k-means in pose space; pick the real camera nearest each centroid (even density)."""
    cand, feats = _pose_features(scene, w_dir)
    k = min(n, len(cand))
    rng = np.random.default_rng(seed)
    cent = feats[rng.choice(len(cand), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((feats[:, None] - cent[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            m = lab == j
            if m.any():
                cent[j] = feats[m].mean(0)
    picked: list[int] = []
    for j in range(k):
        order = np.argsort(((feats - cent[j]) ** 2).sum(-1))
        picked.append(int(next(i for i in order if i not in picked)))
    return [int(cand[i]) for i in picked]


SELECTORS: dict[str, Callable] = {
    "fps": fps,
    "fps_pos": lambda s, n, seed: fps(s, n, seed, w_dir=0.0),
    "fps_dir1": lambda s, n, seed: fps(s, n, seed, w_dir=1.0),
    "kmeans": kmeans,
    "kmeans_dir1": lambda s, n, seed: kmeans(s, n, seed, w_dir=1.0),
}
