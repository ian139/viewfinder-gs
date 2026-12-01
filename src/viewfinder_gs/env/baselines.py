"""Baseline and RL policy wrappers sharing a unified `BasePolicy` protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from viewfinder_gs.env.features import (
    CANDIDATE_FEATURE_DIM_RECON,
    FEAT_CAPTURED,
    FEAT_DIST_FROM_LAST,
    FEAT_EMPTY_GRID_RATIO,
    FEAT_FRUSTUM_DENSITY,
    FEAT_LOOK_SLICE,
    FEAT_LOW_OPACITY_RATIO,
    FEAT_MIN_ANGULAR_SEP,
    FEAT_MIN_DIST,
    FEAT_NOVEL_SURFACE_VIS,
    FEAT_POS_SLICE,
)


@runtime_checkable
class BasePolicy(Protocol):
    """Unified policy protocol consumed by `env`, `arena`, and `bridge`."""

    name: str

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        """Select a valid unmasked candidate action index."""
        ...

    def reset(self, seed: int | None = None) -> None:
        """Reset per-episode policy state."""
        ...


def _valid_indices(action_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(action_mask, dtype=bool)
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        raise ValueError("No valid actions available in action_mask.")
    return valid


class RandomPolicy:
    """Uniform random policy over unmasked candidate views."""

    name: str = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = seed
        self._rng = np.random.default_rng(self._seed)

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        del obs
        valid = _valid_indices(action_mask)
        return int(self._rng.choice(valid))


class FarthestViewPolicy:
    """Greedy policy picking the uncaptured view farthest from the captured set."""

    name: str = "farthest"

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        valid = _valid_indices(action_mask)
        feats = np.asarray(obs["candidate_features"], dtype=np.float32)
        min_dists = feats[valid, FEAT_MIN_DIST]
        best_local = int(np.argmax(min_dists))
        return int(valid[best_local])


class PoseFPSPolicy:
    """Farthest-point sampling in (position, view-direction) pose space.

    Picks the uncaptured camera whose pose is farthest from every captured pose,
    i.e. greedy k-center. Shrinking the largest pose gap keeps any angle from being
    left without a nearby photo, which is what a final splat needs to be usable
    from every viewpoint (see colab/select_eval.py studies).
    """

    name: str = "fps"

    def __init__(self, dir_weight: float = 1.0) -> None:
        self.dir_weight = float(dir_weight)

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        valid = _valid_indices(action_mask)
        feats = np.asarray(obs["candidate_features"], dtype=np.float64)
        pos = feats[:, FEAT_POS_SLICE]
        look = feats[:, FEAT_LOOK_SLICE]
        look = look / np.maximum(np.linalg.norm(look, axis=1, keepdims=True), 1e-9)
        pos = pos / max(float(np.ptp(pos, axis=0).max()), 1e-9)
        pose = np.concatenate([pos, self.dir_weight * look], axis=1)
        captured = np.flatnonzero(feats[:, FEAT_CAPTURED] > 0.5)
        if captured.size == 0:
            return int(valid[0])
        d = np.linalg.norm(pose[valid, None, :] - pose[None, captured, :], axis=-1).min(axis=1)
        return int(valid[int(np.argmax(d))])


class CoverageHeuristicPolicy:
    """Heuristic policy maximizing combined spatial + angular diversity with mild travel awareness."""

    name: str = "coverage"

    def __init__(
        self,
        spatial_weight: float = 0.55,
        angular_weight: float = 0.45,
        travel_penalty: float = 0.08,
    ) -> None:
        self.spatial_weight = float(spatial_weight)
        self.angular_weight = float(angular_weight)
        self.travel_penalty = float(travel_penalty)

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        valid = _valid_indices(action_mask)
        feats = np.asarray(obs["candidate_features"], dtype=np.float32)

        min_dist = feats[valid, FEAT_MIN_DIST]
        min_ang = feats[valid, FEAT_MIN_ANGULAR_SEP]
        dist_last = feats[valid, FEAT_DIST_FROM_LAST]

        # Scale-invariant normalization across currently valid candidates
        spatial_score = min_dist / (float(np.max(min_dist)) + 1e-8)
        angular_score = min_ang / (float(np.max(min_ang)) + 1e-8)
        travel_score = dist_last / (float(np.max(dist_last)) + 1e-8)

        score = (
            self.spatial_weight * spatial_score
            + self.angular_weight * angular_score
            - self.travel_penalty * travel_score
        )
        best_local = int(np.argmax(score))
        return int(valid[best_local])


class UncertaintyHeuristicPolicy:
    """Reconstruction-aware heuristic targeting uncertain / under-covered 3DGS regions.

    When 3DGS visibility features are present (`candidate_features.shape[1] >= 14`),
    combines viewing-angle novelty (`novel_surface_visibility`), uncertain-opacity
    splats (`low_opacity_ratio`), image-grid holes (`empty_grid_ratio`), and scene
    visibility (`frustum_density`) with geometric coverage diversity. Gracefully falls
    back to geometric coverage when only 10 base features are provided.
    """

    name: str = "uncertainty"

    def __init__(
        self,
        novelty_weight: float = 0.32,
        opacity_weight: float = 0.20,
        hole_weight: float = 0.13,
        spatial_weight: float = 0.22,
        angular_weight: float = 0.13,
        travel_penalty: float = 0.05,
    ) -> None:
        self.novelty_weight = float(novelty_weight)
        self.opacity_weight = float(opacity_weight)
        self.hole_weight = float(hole_weight)
        self.spatial_weight = float(spatial_weight)
        self.angular_weight = float(angular_weight)
        self.travel_penalty = float(travel_penalty)

    def reset(self, seed: int | None = None) -> None:
        del seed

    @staticmethod
    def _norm(vals: np.ndarray) -> np.ndarray:
        vmax = float(np.max(vals))
        return vals / (vmax + 1e-8) if vmax > 1e-8 else np.zeros_like(vals)

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        valid = _valid_indices(action_mask)
        feats = np.asarray(obs["candidate_features"], dtype=np.float32)

        spatial_score = self._norm(feats[valid, FEAT_MIN_DIST])
        angular_score = self._norm(feats[valid, FEAT_MIN_ANGULAR_SEP])
        travel_score = self._norm(feats[valid, FEAT_DIST_FROM_LAST])

        if feats.shape[1] >= CANDIDATE_FEATURE_DIM_RECON:
            density = feats[valid, FEAT_FRUSTUM_DENSITY]
            low_alpha = self._norm(feats[valid, FEAT_LOW_OPACITY_RATIO])
            novel_vis = self._norm(feats[valid, FEAT_NOVEL_SURFACE_VIS])
            empty_grid = self._norm(feats[valid, FEAT_EMPTY_GRID_RATIO])
            # Gently prefer views that actually observe scene geometry over empty space
            vis_gate = 0.35 + 0.65 * np.sqrt(np.clip(self._norm(density), 0.0, 1.0))

            recon_score = vis_gate * (
                self.novelty_weight * novel_vis
                + self.opacity_weight * low_alpha
                + self.hole_weight * empty_grid
            )
            score = (
                recon_score
                + self.spatial_weight * spatial_score
                + self.angular_weight * angular_score
                - self.travel_penalty * travel_score
            )
        else:
            score = (
                0.55 * spatial_score
                + 0.45 * angular_score
                - self.travel_penalty * travel_score
            )

        best_local = int(np.argmax(score))
        return int(valid[best_local])


class SB3MaskablePolicy:
    """Wrapper adapting a saved `sb3_contrib.MaskablePPO` checkpoint to `BasePolicy`."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model: Any | None = None,
        deterministic: bool = True,
        device: str = "auto",
        name: str | None = None,
    ) -> None:
        if model is None and model_path is None:
            raise ValueError("Provide either `model_path` or `model`.")
        if model is not None:
            self.model = model
            self.model_path = Path(model_path) if model_path is not None else None
        else:
            from sb3_contrib import MaskablePPO

            self.model_path = Path(model_path)  # type: ignore[arg-type]
            self.model = MaskablePPO.load(str(self.model_path), device=device)

        self.deterministic = bool(deterministic)
        if name is not None:
            self.name = name
        elif self.model_path is not None:
            self.name = f"ppo:{self.model_path.stem}"
        else:
            self.name = "ppo"

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        deterministic: bool = True,
        name: str = "ppo",
    ) -> SB3MaskablePolicy:
        return cls(model=model, deterministic=deterministic, name=name)

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        mask = np.asarray(action_mask, dtype=bool)
        if not np.any(mask):
            raise ValueError("No valid actions available in action_mask.")
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        chosen = int(np.asarray(action).item())
        if not mask[chosen]:
            raise RuntimeError(
                f"MaskablePPO selected masked action {chosen}; valid count={int(mask.sum())}."
            )
        return chosen


def make_policy(spec: str, seed: int = 0) -> BasePolicy:
    """Construct a policy from a CLI/arena spec string.

    Supported specs:
    - ``"random"``
    - ``"farthest"``
    - ``"coverage"``
    - ``"uncertainty"``
    - ``"ppo:<checkpoint.zip>"``
    - ``"attention:<checkpoint.pt>"``
    - ``"visual:<checkpoint.pt>"``
    """
    if spec == "random":
        return RandomPolicy(seed=seed)
    if spec == "fps":
        return PoseFPSPolicy()
    if spec == "farthest":
        return FarthestViewPolicy()
    if spec == "coverage":
        return CoverageHeuristicPolicy()
    if spec == "uncertainty":
        return UncertaintyHeuristicPolicy()
    if spec.startswith("ppo:"):
        ckpt = spec[len("ppo:") :]
        return SB3MaskablePolicy(ckpt)
    if spec.startswith("attention:"):
        from viewfinder_gs.env.attention_policy import AttentionPointerPolicy

        ckpt = spec[len("attention:") :]
        return AttentionPointerPolicy(ckpt, seed=seed)
    if spec.startswith("visual:"):
        from viewfinder_gs.env.visual_policy import VisualPointerPolicy

        ckpt = spec[len("visual:") :]
        return VisualPointerPolicy(ckpt, seed=seed)
    raise ValueError(
        f"Unknown policy spec {spec!r}. Expected 'random', 'farthest', 'coverage', "
        f"'uncertainty', 'ppo:<path>', 'attention:<path>', or 'visual:<path>'."
    )
