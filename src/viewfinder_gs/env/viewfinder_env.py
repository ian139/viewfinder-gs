"""Gymnasium Active View Planning (Next-Best-View) RL environment over `perf-gs`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from viewfinder_gs.core import (
    VISUAL_STAT_DIM,
    GSTrainer,
    IncrementalGSTrainer,
    MockGSTrainer,
    SceneBundle,
    compute_candidate_visibility_features,
    probe_candidate_renders,
)
from viewfinder_gs.env.features import (
    CANDIDATE_FEATURE_DIM,
    CANDIDATE_FEATURE_DIM_RECON,
    GLOBAL_STATE_DIM,
    build_global_state,
    build_observation,
    compute_candidate_features,
)


class ViewfinderEnv(gym.Env):
    """Discrete Next-Best-View Active View Planning environment with action masking.

    Each episode begins with `initial_views` captured views from the scene's candidate
    split (`scene.candidate_indices`, strictly disjoint from `scene.eval_indices`).
    At each step, the agent chooses an uncaptured candidate view index in `0..N-1`;
    the backend trainer adds that view, runs `steps_per_view` Gaussian Splatting
    optimization iterations, and evaluates on the held-out `eval_indices`.

    Reward: ``delta_psnr - travel_cost_weight * step_travel_norm``.
    """

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        scene_path: str | Path | None = None,
        *,
        scene: SceneBundle | None = None,
        trainer: GSTrainer | None = None,
        backend: Literal["mock", "perf-gs"] = "mock",
        budget: int = 15,
        steps_per_view: int = 40,
        init_steps: int | None = None,
        initial_views: int = 1,
        travel_cost_weight: float = 0.0,
        downsample: int = 4,
        holdout_stride: int = 8,
        max_splats: int = 250_000,
        evaluate_each_step: bool = True,
        include_recon_features: bool = False,
        recon_max_points: int = 4096,
        include_visual_probes: bool = False,
        visual_probe_k: int = 12,
        visual_probe_size: tuple[int, int] = (36, 64),
        trainer_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
        final_recon: dict[str, Any] | None = None,
        final_reward_weight: float = 1.0,
        preview_reward_weight: float = 1.0,
    ) -> None:
        super().__init__()

        if scene is None and trainer is not None:
            scene = trainer.scene
        if scene is None:
            if scene_path is None:
                raise ValueError("Provide either `scene_path`, `scene`, or `trainer`.")
            scene = SceneBundle.load(
                scene_path,
                downsample=downsample,
                holdout_stride=holdout_stride,
            )

        self.scene: SceneBundle = scene
        # Optional end-of-episode reward from a proper final reconstruction of the
        # captured photos (core/recon.py): what the user ultimately gets.
        self.final_recon = dict(final_recon) if final_recon else None
        self.final_reward_weight = float(final_reward_weight)
        self.preview_reward_weight = float(preview_reward_weight)
        self.backend: str = backend
        self.budget: int = int(budget)
        self.steps_per_view: int = int(steps_per_view)
        self.init_steps: int = int(steps_per_view if init_steps is None else init_steps)
        self.initial_views: int = int(initial_views)
        self.travel_cost_weight: float = float(travel_cost_weight)
        self.evaluate_each_step: bool = bool(evaluate_each_step)
        self.include_recon_features: bool = bool(include_recon_features)
        self.recon_max_points: int = int(recon_max_points)
        self.include_visual_probes: bool = bool(include_visual_probes)
        self.visual_probe_k: int = max(0, int(visual_probe_k))
        self.visual_probe_size: tuple[int, int] = (
            max(1, int(visual_probe_size[0])),
            max(1, int(visual_probe_size[1])),
        )
        self.candidate_feature_dim: int = (
            CANDIDATE_FEATURE_DIM_RECON if self.include_recon_features else CANDIDATE_FEATURE_DIM
        )
        self.render_mode = render_mode

        self.candidate_indices: tuple[int, ...] = tuple(int(i) for i in scene.candidate_indices)
        self.n_candidates: int = len(self.candidate_indices)

        if self.n_candidates < 2:
            raise ValueError(f"Scene must have at least 2 candidate views, got {self.n_candidates}.")
        if self.initial_views < 1 or self.initial_views >= self.n_candidates:
            raise ValueError(
                f"initial_views must be in [1, {self.n_candidates - 1}], got {self.initial_views}."
            )
        if self.budget < 1:
            raise ValueError(f"budget must be >= 1, got {self.budget}.")
        if self.initial_views + self.budget > self.n_candidates:
            raise ValueError(
                f"initial_views ({self.initial_views}) + budget ({self.budget}) exceeds "
                f"available candidate views ({self.n_candidates})."
            )

        self._owns_trainer: bool = trainer is None
        if trainer is not None:
            self.trainer: GSTrainer = trainer
        else:
            extra_kwargs = dict(trainer_kwargs or {})
            if backend == "mock":
                self.trainer = MockGSTrainer(scene, max_splats=max_splats, **extra_kwargs)
            elif backend == "perf-gs":
                self.trainer = IncrementalGSTrainer(scene, max_splats=max_splats, **extra_kwargs)
            else:
                raise ValueError(f"Unknown backend {backend!r}. Expected 'mock' or 'perf-gs'.")

        self.max_splats: int = int(getattr(self.trainer, "max_splats", max_splats))

        # Pre-slice candidate-only geometric matrices for O(N * K) observation construction.
        cand_idx_arr = np.asarray(self.candidate_indices, dtype=np.int64)
        self._cand_norm_pos: np.ndarray = np.asarray(
            scene.candidate_normalized_positions, dtype=np.float32
        )
        self._cand_look_dirs: np.ndarray = np.asarray(scene.candidate_look_dirs, dtype=np.float32)
        self._cand_dist_world: np.ndarray = np.asarray(
            scene.pairwise_distances[np.ix_(cand_idx_arr, cand_idx_arr)], dtype=np.float32
        )
        self._cand_dist_norm: np.ndarray = np.asarray(
            scene.pairwise_normalized_distances[np.ix_(cand_idx_arr, cand_idx_arr)],
            dtype=np.float32,
        )
        self._cand_angle_norm: np.ndarray = (
            np.asarray(
                scene.pairwise_view_angles[np.ix_(cand_idx_arr, cand_idx_arr)],
                dtype=np.float32,
            )
            / np.float32(np.pi)
        )

        self.action_space = spaces.Discrete(self.n_candidates)
        obs_spaces: dict[str, spaces.Space] = {
            "candidate_features": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.n_candidates, self.candidate_feature_dim),
                dtype=np.float32,
            ),
            "global_state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(GLOBAL_STATE_DIM,),
                dtype=np.float32,
            ),
            "action_mask": spaces.Box(
                low=0,
                high=1,
                shape=(self.n_candidates,),
                dtype=np.int8,
            ),
        }
        if self.include_visual_probes:
            probe_h, probe_w = self.visual_probe_size
            obs_spaces["probe_images"] = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.visual_probe_k, 3, probe_h, probe_w),
                dtype=np.float32,
            )
            obs_spaces["probe_indices"] = spaces.Box(
                low=-1,
                high=max(self.n_candidates - 1, 0),
                shape=(self.visual_probe_k,),
                dtype=np.int64,
            )
            obs_spaces["probe_stats"] = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.n_candidates, VISUAL_STAT_DIM),
                dtype=np.float32,
            )
            obs_spaces["probe_mask"] = spaces.Box(
                low=0,
                high=1,
                shape=(self.n_candidates,),
                dtype=np.int8,
            )
        self.observation_space = spaces.Dict(obs_spaces)

        # Episode state (initialized properly in reset())
        self._captured_mask: np.ndarray = np.zeros(self.n_candidates, dtype=bool)
        self._captured_order: list[int] = []
        self._last_cand_idx: int | None = None
        self._step_count: int = 0
        self._current_psnr: float = 0.0
        self._current_ssim: float = 0.0
        self._last_delta_psnr: float = 0.0
        self._n_gaussians: int = 0
        self._cumulative_travel_norm: float = 0.0
        self._initialized: bool = False

    def action_masks(self) -> np.ndarray:
        """Return boolean action mask of shape `(N,)` where True = uncaptured view."""
        return (~self._captured_mask).copy()

    def _get_obs(self) -> dict[str, np.ndarray]:
        recon_features: np.ndarray | None = None
        if self.include_recon_features:
            means, opacities = self.trainer.get_active_gaussians_sample(
                max_points=self.recon_max_points
            )
            recon_features = compute_candidate_visibility_features(
                self.scene,
                self.candidate_indices,
                self.trainer.active_views,
                means,
                opacities,
                max_points=self.recon_max_points,
            )

        candidate_features = compute_candidate_features(
            self._cand_norm_pos,
            self._cand_look_dirs,
            self._captured_mask,
            pairwise_dist_norm=self._cand_dist_norm,
            pairwise_angle_norm=self._cand_angle_norm,
            last_candidate_idx=self._last_cand_idx,
            recon_features=recon_features,
        )
        global_state = build_global_state(
            step_count=self._step_count,
            budget=self.budget,
            current_psnr=self._current_psnr,
            current_ssim=self._current_ssim,
            last_delta_psnr=self._last_delta_psnr,
            n_gaussians=self._n_gaussians,
            max_splats=self.max_splats,
            cumulative_travel_norm=self._cumulative_travel_norm,
        )
        mask = self.action_masks()
        obs = build_observation(
            candidate_features=candidate_features,
            global_state=global_state,
            action_mask=mask,
        )
        if self.include_visual_probes:
            probe_h, probe_w = self.visual_probe_size
            probe = probe_candidate_renders(
                self.trainer,
                self.scene,
                self.candidate_indices,
                mask,
                candidate_features,
                probe_k=self.visual_probe_k,
                height=probe_h,
                width=probe_w,
            )
            obs["probe_images"] = probe.probe_images
            obs["probe_indices"] = probe.probe_indices
            obs["probe_stats"] = probe.probe_stats
            obs["probe_mask"] = probe.probe_mask.astype(np.int8)
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)

        opts = options or {}
        if "initial_candidate_indices" in opts:
            init_cand_indices = [int(i) for i in opts["initial_candidate_indices"]]
            if len(init_cand_indices) < 1 or len(set(init_cand_indices)) != len(init_cand_indices):
                raise ValueError(
                    f"initial_candidate_indices must be non-empty and unique, got {init_cand_indices}."
                )
            for idx in init_cand_indices:
                if idx < 0 or idx >= self.n_candidates:
                    raise ValueError(
                        f"initial candidate index {idx} out of range [0, {self.n_candidates - 1}]."
                    )
        else:
            sampled = self.np_random.choice(
                self.n_candidates, size=self.initial_views, replace=False
            )
            init_cand_indices = [int(i) for i in sampled]

        initial_cam_indices = [self.candidate_indices[i] for i in init_cand_indices]
        trainer_seed = int(self.np_random.integers(0, 2**31 - 1))

        self._captured_mask = np.zeros(self.n_candidates, dtype=bool)
        self._captured_mask[init_cand_indices] = True
        self._captured_order = list(init_cand_indices)
        self._last_cand_idx = init_cand_indices[-1]
        self._step_count = 0
        self._cumulative_travel_norm = 0.0
        self._last_delta_psnr = 0.0

        metrics = self.trainer.reset(
            initial_view_indices=initial_cam_indices,
            seed=trainer_seed,
            init_steps=self.init_steps,
        )
        self._current_psnr = float(metrics.eval_psnr)
        self._current_ssim = float(metrics.eval_ssim)
        self._n_gaussians = int(metrics.n_gaussians)
        self._initialized = True

        obs = self._get_obs()
        info = {
            "psnr": self._current_psnr,
            "ssim": self._current_ssim,
            "delta_psnr": 0.0,
            "chosen_cam_idx": int(initial_cam_indices[-1]),
            "chosen_action": int(init_cand_indices[-1]),
            "initial_cam_indices": list(initial_cam_indices),
            "travel_dist": 0.0,
            "travel_dist_norm": 0.0,
            "cumulative_travel_norm": 0.0,
            "n_gaussians": self._n_gaussians,
            "step_time_s": float(metrics.step_time_s),
            "step": 0,
            "total_iters": int(metrics.total_iters),
            "active_views": tuple(int(v) for v in metrics.active_views),
        }
        return obs, info

    def step(
        self, action: int | np.integer
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if not self._initialized:
            raise RuntimeError("Call reset() before step().")

        act = int(action)
        if act < 0 or act >= self.n_candidates:
            raise ValueError(f"Action {act} out of bounds for Discrete({self.n_candidates}).")
        if self._captured_mask[act]:
            raise ValueError(
                f"Action {act} (camera {self.candidate_indices[act]}) has already been captured."
            )

        assert self._last_cand_idx is not None
        step_travel_world = float(self._cand_dist_world[self._last_cand_idx, act])
        step_travel_norm = float(self._cand_dist_norm[self._last_cand_idx, act])
        self._cumulative_travel_norm += step_travel_norm

        self._captured_mask[act] = True
        self._captured_order.append(act)
        self._last_cand_idx = act
        self._step_count += 1

        cam_idx = self.candidate_indices[act]
        metrics = self.trainer.add_view_and_train(
            cam_idx,
            steps=self.steps_per_view,
            evaluate=self.evaluate_each_step,
        )

        prev_psnr = self._current_psnr
        new_psnr = float(metrics.eval_psnr)
        delta_psnr = new_psnr - prev_psnr
        reward = float(
            self.preview_reward_weight * delta_psnr - self.travel_cost_weight * step_travel_norm
        )

        self._current_psnr = new_psnr
        self._current_ssim = float(metrics.eval_ssim)
        self._last_delta_psnr = delta_psnr
        self._n_gaussians = int(metrics.n_gaussians)

        terminated = bool(self._step_count >= self.budget or np.all(self._captured_mask))
        truncated = False

        final_info: dict[str, Any] = {}
        if terminated and self.final_recon is not None:
            final_info = self._final_reconstruction(metrics.active_views)
            reward += self.final_reward_weight * final_info["final_score"]

        obs = self._get_obs()
        info = {
            "psnr": self._current_psnr,
            "ssim": self._current_ssim,
            "delta_psnr": delta_psnr,
            "chosen_cam_idx": int(cam_idx),
            "chosen_action": act,
            "travel_dist": step_travel_world,
            "travel_dist_norm": step_travel_norm,
            "cumulative_travel_norm": self._cumulative_travel_norm,
            "n_gaussians": self._n_gaussians,
            "step_time_s": float(metrics.step_time_s),
            "step": self._step_count,
            "total_iters": int(metrics.total_iters),
            "active_views": tuple(int(v) for v in metrics.active_views),
            **final_info,
        }
        return obs, reward, terminated, truncated, info

    def _final_reconstruction(self, views: Any) -> dict[str, Any]:
        """Run the final reconstruction on ``views``; score = psnr + 0.5 * worst-view psnr."""
        from viewfinder_gs.core.recon import reconstruct

        kw = dict(self.final_recon or {})
        device = getattr(self.trainer, "device", None)
        sessions = getattr(self.trainer, "slang_sessions", None)
        if device is None:  # mock backend: no real reconstruction available
            return {"final_psnr": float(self._current_psnr), "final_ssim": float(self._current_ssim),
                    "final_worst_psnr": float(self._current_psnr),
                    "final_score": 1.5 * float(self._current_psnr)}
        res = reconstruct(self.scene, [int(v) for v in views], device=device,
                          slang_sessions=sessions, **kw)
        return {
            "final_psnr": float(res.psnr),
            "final_ssim": float(res.ssim),
            "final_worst_psnr": float(res.worst_psnr),
            "final_score": float(res.psnr + 0.5 * res.worst_psnr),
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        cam_idx = (
            self.scene.eval_indices[0]
            if len(self.scene.eval_indices) > 0
            else self.candidate_indices[self._last_cand_idx or 0]
        )
        img = self.trainer.render_view(int(cam_idx))
        return np.clip(np.asarray(img, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)

    def close(self) -> None:
        if self._owns_trainer and self.trainer is not None:
            self.trainer.close()
        super().close()
