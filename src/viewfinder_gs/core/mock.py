"""Fast deterministic geometric-coverage MockGSTrainer matching IncrementalGSTrainer."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from viewfinder_gs.core.scene import SceneBundle
from viewfinder_gs.core.trainer import EvalMetrics, StepMetrics


class MockGSTrainer:
    """CPU-only deterministic mock of ``IncrementalGSTrainer``.

    Models held-out PSNR/SSIM via geometric spatial proximity + viewing-angle
    coverage + multi-view angular diversity over ``SceneBundle``, running in
    sub-millisecond steps for fast unit testing and PPO prototyping.
    """

    def __init__(
        self,
        scene: SceneBundle,
        *,
        max_splats: int = 250_000,
        eval_subsample: int | None = None,
        sigma_dist: float = 0.45,
        sigma_angle: float = 0.65,
        obs_alpha: float = 0.72,
        psnr_base: float = 12.5,
        psnr_gain: float = 16.5,
        iter_tau: float = 120.0,
        **_: Any,
    ) -> None:
        self.scene = scene
        self.max_splats = int(max_splats)
        self.eval_subsample = eval_subsample
        self.sigma_dist = float(sigma_dist)
        self.sigma_angle = float(sigma_angle)
        self.obs_alpha = float(obs_alpha)
        self.psnr_base = float(psnr_base)
        self.psnr_gain = float(psnr_gain)
        self.iter_tau = float(iter_tau)

        self._candidate_set = frozenset(scene.candidate_indices)
        self._default_eval_indices = self._resolve_default_eval_indices()

        # Precompute (N_all, N_all) single-pair observation quality matrix q(e, c).
        d_norm = scene.pairwise_normalized_distances.astype(np.float64)
        theta = scene.pairwise_view_angles.astype(np.float64)
        self._pair_quality = (
            np.exp(-0.5 * (d_norm / max(self.sigma_dist, 1e-6)) ** 2)
            * np.exp(-0.5 * (theta / max(self.sigma_angle, 1e-6)) ** 2)
        ).astype(np.float64)

        self._active_views: list[int] = []
        self._step: int = 0
        self._total_iters: int = 0
        self._seed: int = 0
        self._closed = False

        # Deterministic point-cloud cache for get_active_gaussians_sample (zero eval leakage).
        raw_means = np.asarray(scene.colmap.initial_points.get("means", []), dtype=np.float32)
        if raw_means.ndim == 2 and raw_means.shape[0] > 0 and raw_means.shape[1] == 3:
            cap = 16_384
            if raw_means.shape[0] > cap:
                idx = np.linspace(0, raw_means.shape[0] - 1, cap, dtype=np.int64)
                self._surrogate_means = np.ascontiguousarray(raw_means[idx], dtype=np.float32)
            else:
                self._surrogate_means = np.ascontiguousarray(raw_means, dtype=np.float32)
        else:
            # Fallback synthetic point cloud around scene center if COLMAP cloud is empty.
            rng = np.random.default_rng(0)
            pts = rng.normal(size=(512, 3)).astype(np.float32)
            pts /= np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-6)
            self._surrogate_means = (
                scene.scene_center[None, :] + pts * np.float32(0.35 * scene.scene_extent)
            ).astype(np.float32)

    def _resolve_default_eval_indices(self) -> tuple[int, ...]:
        eval_idx = self.scene.eval_indices
        if self.eval_subsample is None or self.eval_subsample >= len(eval_idx):
            return eval_idx
        k = max(1, int(self.eval_subsample))
        chosen = np.linspace(0, len(eval_idx) - 1, k, dtype=int)
        return tuple(eval_idx[int(i)] for i in chosen)

    @property
    def active_views(self) -> tuple[int, ...]:
        return tuple(self._active_views)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MockGSTrainer has been closed.")

    def _validate_candidate(self, view_idx: int) -> None:
        if view_idx not in self._candidate_set:
            raise ValueError(
                f"view_idx={view_idx} is not a valid candidate view "
                f"(held-out eval views cannot be trained on)."
            )

    def _view_coverages(self, eval_indices: tuple[int, ...]) -> np.ndarray:
        """Per-eval-view noisy-OR coverage in [0, 1]."""
        if not self._active_views or not eval_indices:
            return np.zeros(len(eval_indices), dtype=np.float64)
        q = self._pair_quality[np.ix_(list(eval_indices), self._active_views)]
        miss_prob = np.prod(1.0 - self.obs_alpha * q, axis=1)
        return 1.0 - miss_prob

    def _angular_diversity_bonus(self) -> float:
        """Normalized angular spread of the active camera set in [0, 1]."""
        n = len(self._active_views)
        if n <= 1:
            return 0.0
        sub_angles = self.scene.pairwise_view_angles[np.ix_(self._active_views, self._active_views)]
        # Mean nearest-neighbor angular separation plus mean overall angular spread.
        masked = sub_angles + np.eye(n, dtype=np.float32) * 10.0
        mean_nn = float(np.mean(np.min(masked, axis=1)))
        mean_all = float((np.sum(sub_angles)) / (n * (n - 1)))
        # Normalize against ~pi/2 (good 360-degree orbit spread).
        return float(np.clip(0.5 * (mean_all / (np.pi * 0.5)) + 0.5 * (mean_nn / 0.6), 0.0, 1.0))

    def _current_n_gaussians(self) -> int:
        base = max(1, self.scene.initial_gaussian_count)
        grown = int(base * (1.0 + 0.08 * len(self._active_views) + 0.0005 * self._total_iters))
        return min(self.max_splats, grown)

    def reset(
        self,
        initial_view_indices: list[int],
        seed: int = 0,
        init_steps: int = 40,
    ) -> StepMetrics:
        self._ensure_open()
        if not initial_view_indices:
            raise ValueError("initial_view_indices must be non-empty.")

        deduped: list[int] = []
        seen: set[int] = set()
        for idx in initial_view_indices:
            v = int(idx)
            self._validate_candidate(v)
            if v not in seen:
                seen.add(v)
                deduped.append(v)

        t0 = time.perf_counter()
        self._seed = int(seed)
        self._active_views = deduped
        self._step = 0
        self._total_iters = max(0, int(init_steps))

        eval_metrics = self.evaluate()
        return StepMetrics(
            step=0,
            view_idx=self._active_views[-1],
            active_views=tuple(self._active_views),
            n_gaussians=eval_metrics.n_gaussians,
            eval_psnr=eval_metrics.psnr,
            eval_ssim=eval_metrics.ssim,
            step_time_s=time.perf_counter() - t0,
            total_iters=self._total_iters,
        )

    def add_view_and_train(
        self,
        view_idx: int,
        steps: int = 40,
        evaluate: bool = True,
    ) -> StepMetrics:
        self._ensure_open()
        if not self._active_views:
            raise RuntimeError("Trainer must be reset() before calling add_view_and_train().")

        v = int(view_idx)
        self._validate_candidate(v)

        t0 = time.perf_counter()
        if v not in self._active_views:
            self._active_views.append(v)
        self._step += 1
        self._total_iters += max(0, int(steps))

        if evaluate:
            eval_metrics = self.evaluate()
            n_gaussians = eval_metrics.n_gaussians
            eval_psnr = eval_metrics.psnr
            eval_ssim = eval_metrics.ssim
        else:
            n_gaussians = self._current_n_gaussians()
            eval_psnr = 0.0
            eval_ssim = 0.0

        return StepMetrics(
            step=self._step,
            view_idx=v,
            active_views=tuple(self._active_views),
            n_gaussians=n_gaussians,
            eval_psnr=eval_psnr,
            eval_ssim=eval_ssim,
            step_time_s=time.perf_counter() - t0,
            total_iters=self._total_iters,
        )

    def evaluate(self, eval_indices: list[int] | None = None) -> EvalMetrics:
        self._ensure_open()
        t0 = time.perf_counter()
        indices = self._default_eval_indices if eval_indices is None else tuple(int(i) for i in eval_indices)

        coverages = self._view_coverages(indices)
        mean_cov = float(np.mean(coverages)) if coverages.size > 0 else 0.0
        div_bonus = self._angular_diversity_bonus()
        iter_factor = 1.0 - float(np.exp(-max(self._total_iters, 1) / max(self.iter_tau, 1e-6)))
        iter_factor = 0.55 + 0.45 * iter_factor

        score = np.clip((0.88 * mean_cov + 0.12 * div_bonus) * iter_factor, 0.0, 1.0)
        psnr = float(self.psnr_base + self.psnr_gain * score)
        ssim = float(np.clip(0.35 + 0.58 * score, 0.0, 0.99))

        return EvalMetrics(
            psnr=psnr,
            ssim=ssim,
            n_gaussians=self._current_n_gaussians(),
            eval_time_s=time.perf_counter() - t0,
        )

    def render_view(self, cam_idx: int) -> np.ndarray:
        """Return a deterministic ``(H, W, 3)`` float32 preview reflecting view coverage."""
        self._ensure_open()
        c = int(cam_idx)
        cov = float(self._view_coverages((c,))[0]) if self._active_views else 0.0

        if self.scene.targets_srgb:
            gt = self.scene.targets_srgb[c][..., :3]
            blur_sigma = max(0.0, (1.0 - cov) * 6.0)
            if blur_sigma > 0.1:
                rendered = gaussian_filter(gt, sigma=(blur_sigma, blur_sigma, 0.0))
            else:
                rendered = gt.copy()
            # Slightly desaturate/darken uncovered views for clear visual progression.
            gray = np.mean(rendered, axis=-1, keepdims=True)
            blend = 0.35 + 0.65 * cov
            rendered = blend * rendered + (1.0 - blend) * (0.5 * gray + 0.15)
            return np.ascontiguousarray(np.clip(rendered, 0.0, 1.0), dtype=np.float32)

        # Fallback synthetic gradient if SceneBundle was loaded with load_images=False.
        h, w = self.scene.height, self.scene.width
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        img = np.stack(
            [
                np.broadcast_to(xs * (0.4 + 0.6 * cov), (h, w)),
                np.broadcast_to(ys * (0.4 + 0.6 * cov), (h, w)),
                np.full((h, w), 0.2 + 0.6 * cov, dtype=np.float32),
            ],
            axis=-1,
        )
        return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)

    def get_active_gaussians_sample(
        self,
        max_points: int = 8192,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a deterministic geometric surrogate `(means_xyz, opacities)` for active splats.

        Opacities reflect how well each 3D point has been observed by `self._active_views`
        and how many optimization iterations have elapsed (strictly zero eval leakage).
        """
        self._ensure_open()
        pts = self._surrogate_means
        n = pts.shape[0]
        if n == 0 or max_points <= 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        if n > max_points:
            idx = np.linspace(0, n - 1, int(max_points), dtype=np.int64)
            pts = pts[idx]

        if not self._active_views:
            opacities = np.full(pts.shape[0], 0.12, dtype=np.float32)
            return pts.copy(), opacities

        cap_centers = self.scene.camera_centers[self._active_views].astype(np.float32)  # (K, 3)
        cap_looks = self.scene.look_dirs[self._active_views].astype(np.float32)  # (K, 3)

        # Check how many captured cameras observe each 3D point inside a ~60-deg half-FOV cone.
        # Vectorized: (K, M, 3)
        rays = pts[None, :, :] - cap_centers[:, None, :]
        dists = np.maximum(np.linalg.norm(rays, axis=-1), 1e-6)  # (K, M)
        cos_theta = np.sum(rays * cap_looks[:, None, :], axis=-1) / dists  # (K, M)
        # Soft observation weight per active camera
        obs_weight = np.where(cos_theta > 0.5, np.clip((cos_theta - 0.5) / 0.5, 0.0, 1.0), 0.0)
        n_obs = np.sum(obs_weight, axis=0)  # (M,)

        iter_factor = 1.0 - float(np.exp(-max(self._total_iters, 1) / max(self.iter_tau, 1e-6)))
        iter_factor = 0.45 + 0.55 * iter_factor
        opacities = 0.12 + 0.80 * (1.0 - np.exp(-0.85 * n_obs * iter_factor))
        opacities = np.clip(opacities, 0.05, 0.98).astype(np.float32)
        return pts.copy(), opacities

    def close(self) -> None:
        self._closed = True
