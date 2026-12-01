"""Incremental 3DGS trainer wrapping perf-gs with a persistent GPU device & pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

try:
    from trainer.backend.compute.device import create_device
    from trainer.backend.render.pipeline import TrainingPipeline
    from trainer.common.metrics import psnr as psnr_image
    from trainer.common.metrics import ssim as ssim_image
    from trainer.config.config import (
        AdamLRs,
        AppearanceConfig,
        DensificationProperties,
        DensifyConfig,
        IterationContextualVariables,
        LossConfig,
        RasterConfig,
        RegularizationConfig,
        ShaderSpecialization,
        StbnConfig,
    )
    from trainer.config.config_types import DensificationMode
    from trainer.data.parallel import map_ordered
    from trainer.frontend.factory import SlangSessions, shader_defines
    from trainer.frontend.queue_limiter import QueueLimiter
    from trainer.frontend.schedule import AppearanceSchedule, LearningRateSchedule

    _HAS_PERF_GS = True
except ImportError:
    _HAS_PERF_GS = False

from viewfinder_gs.core.scene import SceneBundle


@dataclass(frozen=True)
class EvalMetrics:
    """Held-out evaluation summary."""

    psnr: float
    ssim: float
    n_gaussians: int
    eval_time_s: float


@dataclass(frozen=True)
class StepMetrics:
    """Per-step result returned by ``reset`` and ``add_view_and_train``."""

    step: int
    view_idx: int
    active_views: tuple[int, ...]
    n_gaussians: int
    eval_psnr: float
    eval_ssim: float
    step_time_s: float
    total_iters: int


@runtime_checkable
class GSTrainer(Protocol):
    """Common trainer interface shared by ``IncrementalGSTrainer`` and ``MockGSTrainer``."""

    scene: SceneBundle
    max_splats: int

    @property
    def active_views(self) -> tuple[int, ...]: ...

    def reset(
        self,
        initial_view_indices: list[int],
        seed: int = 0,
        init_steps: int = 40,
    ) -> StepMetrics: ...

    def add_view_and_train(
        self,
        view_idx: int,
        steps: int = 40,
        evaluate: bool = True,
    ) -> StepMetrics: ...

    def evaluate(self, eval_indices: list[int] | None = None) -> EvalMetrics: ...

    def render_view(self, cam_idx: int) -> np.ndarray: ...

    def get_active_gaussians_sample(
        self,
        max_points: int = 8192,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


class IncrementalGSTrainer:
    """Fast incremental 3DGS trainer backed by ``perf-gs``.

    Holds ONE persistent ``spy.Device``, ``SlangSessions``, and ``TrainingPipeline``
    across episode resets so shaders never recompile and GPU buffers are reused.
    Only ``scene.candidate_indices`` are uploaded as training targets, guaranteeing
    held-out ``scene.eval_indices`` are never trained on.
    """

    def __init__(
        self,
        scene: SceneBundle,
        *,
        max_splats: int = 250_000,
        max_sort_pairs: int | None = None,
        densify_mode: str = "simple",
        sh_degree: int = 0,
        init_mode: str = "colmap",
        init_num_points: int = 15_000,
        init_opacity: float = 0.1,
        densify_every: int | None = None,
        densify_from: int | None = None,
        densify_to: int = 1500,
        grad_thresh: float | None = None,
        grow_scale3d: float = 0.01,
        prune_scale3d: float = 0.1,
        lr_horizon: int | None = None,
        recent_view_prob: float | None = None,
        eval_subsample: int | None = None,
        stream_targets: bool = False,
        device: Any = None,
        slang_sessions: SlangSessions | None = None,
        ssim_weight: float = 0.2,
        opacity_reg: float = 0.0,
        scale_reg: float = 0.0,
        band_interval: int | None = None,
    ) -> None:
        if not _HAS_PERF_GS:
            raise ImportError(
                "IncrementalGSTrainer requires electronicarts/perf-gs (`trainer` package). "
                "Install it via scripts/setup.sh or `pip install -e third_party/perf-gs`."
            )
        if not scene.targets_srgb:
            raise ValueError("IncrementalGSTrainer requires SceneBundle loaded with load_images=True.")
        if densify_mode not in ("simple", "none"):
            raise ValueError(f"Unsupported densify_mode={densify_mode!r}; expected 'simple' or 'none'.")
        if init_mode not in ("colmap", "random_cloud"):
            raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'colmap' or 'random_cloud'.")
        if int(init_num_points) < 1:
            raise ValueError(f"init_num_points must be >= 1, got {init_num_points}.")

        required_init_points = (
            int(init_num_points) if init_mode == "random_cloud" else scene.initial_gaussian_count
        )
        if max_splats < required_init_points:
            raise ValueError(
                f"max_splats ({max_splats}) < initial Gaussian count ({required_init_points})."
            )

        self.scene = scene
        self.max_splats = int(max_splats)
        self.densify_mode_name = densify_mode
        self._densify_mode = DensificationMode(densify_mode)
        self.sh_degree = int(sh_degree)
        self.init_mode = str(init_mode)
        self.init_num_points = int(init_num_points)
        self.init_opacity = float(np.clip(init_opacity, 1e-4, 0.999))

        is_random = self.init_mode == "random_cloud"
        default_densify_every = 80 if is_random else 100
        default_densify_from = 120 if is_random else 80
        default_grad_thresh = 0.005 if is_random else 0.0002
        default_lr_horizon = 1500 if is_random else 1000
        default_recent_prob = 0.25 if is_random else 0.5

        self.densify_every = max(
            1, int(default_densify_every if densify_every is None else densify_every)
        )
        self.densify_from = int(default_densify_from if densify_from is None else densify_from)
        self.densify_to = int(densify_to)
        self.grad_thresh = float(default_grad_thresh if grad_thresh is None else grad_thresh)
        self.grow_scale3d = float(grow_scale3d)
        self.prune_scale3d = float(prune_scale3d)
        self.lr_horizon = max(1, int(default_lr_horizon if lr_horizon is None else lr_horizon))
        self.recent_view_prob = float(
            np.clip(default_recent_prob if recent_view_prob is None else recent_view_prob, 0.0, 1.0)
        )
        self.eval_subsample = eval_subsample
        self.stream_targets = bool(stream_targets)

        self._candidate_set = frozenset(scene.candidate_indices)
        if is_random:
            self._initial_points = self._build_random_cloud(seed=0)
            self._morton_min = (scene.scene_center - 3.0 * scene.scene_extent).astype(np.float32)
            self._morton_max = (scene.scene_center + 3.0 * scene.scene_extent).astype(np.float32)
        else:
            self._initial_points = scene.initial_points_copy()
            self._morton_min = scene.morton_min
            self._morton_max = scene.morton_max
        self._default_eval_indices = self._resolve_default_eval_indices()

        spec = ShaderSpecialization(hardness_is_one=True)
        self._owns_device = device is None
        if device is None:
            self.device = create_device(backend="vulkan", defines=shader_defines(spec))
        else:
            self.device = device
        self.slang_sessions = slang_sessions if slang_sessions is not None else SlangSessions(self.device)
        self._slang_session = self.slang_sessions.session_for(spec)

        resolved_sort_pairs = (
            int(max_sort_pairs)
            if max_sort_pairs is not None
            else min(8_000_000, max(2_000_000, self.max_splats * 8))
        )

        if band_interval is None:
            band_interval = (
                max(1, self.lr_horizon // (2 * self.sh_degree)) if self.sh_degree > 0 else self.lr_horizon
            )
        appearance_cfg = AppearanceConfig(sh_degree=self.sh_degree, band_interval=band_interval)

        self.pipeline = TrainingPipeline(
            device=self.device,
            width=scene.width,
            height=scene.height,
            max_splats=self.max_splats,
            max_sort_pairs=resolved_sort_pairs,
            raster_config=RasterConfig(z_near_cull=0.01, cluster_cull=True, mip_enabled=False),
            loss_config=LossConfig(alpha_weight=0.0, ssim_weight=float(ssim_weight), l2_weight=0.0),
            regularization_config=RegularizationConfig(
                opacity_weight=float(opacity_reg), scale_weight=float(scale_reg)
            ),
            appearance_config=appearance_cfg,
            stbn_config=StbnConfig(),
            initial_state=self._initial_points,
            densify_mode=self._densify_mode,
            slang_session=self._slang_session,
        )

        self._queue_limiter = QueueLimiter(self.pipeline.runtime)
        self._lr_schedule = LearningRateSchedule(
            base=AdamLRs(),
            extent=scene.scene_extent,
            mean_steps=self.lr_horizon,
            iterations=self.lr_horizon,
            scale_rotation_decay=(1.0, 1.0),
        )
        self._appearance_schedule = AppearanceSchedule(appearance_cfg)
        self._densify_cfg = DensifyConfig(
            t_opacity=0.005,
            t_big_scale=self.prune_scale3d * scene.scene_extent,
        )

        # Upload ONLY candidate (train) views so held-out eval views can never be trained on.
        candidate_list = list(scene.candidate_indices)
        packed_targets = list(
            map_ordered(
                self.pipeline.targets.pack,
                [scene.targets_srgb[i] for i in candidate_list],
            )
        )
        if self.stream_targets:
            self._target_textures: dict[int, Any] = dict(zip(candidate_list, packed_targets))
        else:
            self._target_textures = {
                i: self.pipeline.targets.upload(packed)
                for i, packed in zip(candidate_list, packed_targets)
            }

        self._active_views: list[int] = []
        self._step: int = 0
        self._total_iters: int = 0
        self._rng = np.random.default_rng(0)
        self._closed = False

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
            raise RuntimeError("IncrementalGSTrainer has been closed.")

    def _validate_candidate(self, view_idx: int) -> None:
        if view_idx not in self._candidate_set:
            raise ValueError(
                f"view_idx={view_idx} is not a valid candidate view "
                f"(held-out eval views cannot be trained on)."
            )

    def _build_random_cloud(self, seed: int) -> dict[str, np.ndarray]:
        """Build a deterministic zero-prior uniform random Gaussian cloud around ``scene_center``.

        Strictly uses only ``scene_center`` and ``scene_extent`` (zero COLMAP 3D point
        positions or colors from uncaptured views).
        """
        rng = np.random.default_rng(int(seed))
        n = self.init_num_points
        half_extent = 2.5 * self.scene.scene_extent
        low = self.scene.scene_center.astype(np.float64) - half_extent
        high = self.scene.scene_center.astype(np.float64) + half_extent
        means = rng.uniform(low=low, high=high, size=(n, 3)).astype(np.float32)

        iso_scale = max(1e-4, 0.05 * self.scene.scene_extent)
        log_scales = np.full((n, 3), np.log(iso_scale), dtype=np.float32)
        rot_quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        opacities = np.full((n,), self.init_opacity, dtype=np.float32)
        # Neutral gray sRGB (0.5, 0.5, 0.5) maps to 0.0 in SH band-0 DC coefficients.
        color_logits = np.zeros((n, 3), dtype=np.float32)
        return {
            "means": means,
            "log_scales": log_scales,
            "rot_quats": rot_quats,
            "opacities": opacities,
            "color_logits": color_logits,
        }

    def _reset_gpu_state(self, seed: int = 0) -> None:
        """Restore Gaussians, Adam moments, gradients, and densification stats cleanly."""
        self.pipeline.runtime.wait_for_idle()
        self._queue_limiter.clear()
        init_pts = (
            self._build_random_cloud(seed=seed)
            if self.init_mode == "random_cloud"
            else self._initial_points
        )
        self.pipeline.load_snapshot(**init_pts, reset_optimizer=True)
        self.pipeline.optimizer.zero_grad()
        self.pipeline.densify_stats.clear()
        if self.pipeline.structure_densifier is not None:
            self.pipeline.structure_densifier.clear_scores()
        self.pipeline.buffers.sort.stats.copy_from_numpy(np.zeros(2, dtype=np.uint32))
        self.pipeline.set_active_sh_degree(0)
        self.pipeline.set_extinction_hardness(1.0)
        self.pipeline.runtime.wait_for_idle()

    def _run_training_iters(self, steps: int, recent_view: int | None) -> None:
        if steps <= 0:
            return
        if not self._active_views:
            raise RuntimeError("No active views to train on; call reset() first.")

        pipeline = self.pipeline
        images = self.scene.colmap.images
        active = self._active_views
        n_active = len(active)

        for _ in range(steps):
            self._total_iters += 1
            if n_active == 1:
                cam_idx = active[0]
            elif recent_view is not None and self._rng.random() < self.recent_view_prob:
                cam_idx = recent_view
            else:
                cam_idx = active[int(self._rng.integers(0, n_active))]

            pipeline.targets.select(self._target_textures[cam_idx])
            self._queue_limiter.before_submit()

            lr_step = min(self._total_iters, self.lr_horizon) - 1
            lrs = self._lr_schedule.at(lr_step)
            sh_deg = self._appearance_schedule.at(self._total_iters)
            track_grad = (
                self._densify_mode == DensificationMode.SIMPLE
                and self._total_iters <= self.densify_to
            )
            contextual = IterationContextualVariables(
                hardness_value=1.0,
                sh_degree=sh_deg,
                densification_variables=DensificationProperties(
                    track_blend_weight=False,
                    track_screen_grad=track_grad,
                ),
            )
            pipeline.train_step(images[cam_idx].camera, lrs=lrs, contextual=contextual)
            self._queue_limiter.record(pipeline.last_submit_id)

            if (
                self._densify_mode == DensificationMode.SIMPLE
                and self.densify_from < self._total_iters <= self.densify_to
                and (self._total_iters - self.densify_from) % self.densify_every == 0
            ):
                pipeline.simple_densifier.run(
                    self._densify_cfg,
                    grad_thresh=self.grad_thresh,
                    scale_thresh=self.scene.scene_extent * self.grow_scale3d,
                    prune_big_scale=self.scene.scene_extent * self.prune_scale3d,
                    allow_scale_prune=False,
                    min_blend_weight=0.0,
                )
                if pipeline.last_submit_id:
                    self._queue_limiter.record(pipeline.last_submit_id)
                with pipeline.commands.recording("densify_tracking"):
                    pipeline.densify_stats.clear()
                pipeline.morton.reorder(
                    self._morton_min,
                    self._morton_max,
                    carry_eta=False,
                )
                if pipeline.last_submit_id:
                    self._queue_limiter.record(pipeline.last_submit_id)

    def reset(
        self,
        initial_view_indices: list[int],
        seed: int = 0,
        init_steps: int = 40,
    ) -> StepMetrics:
        """Reset Gaussians from the initial sparse cloud and train on ``initial_view_indices``."""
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
        self._reset_gpu_state(seed=seed)
        self._rng = np.random.default_rng(seed)
        self._active_views = deduped
        self._step = 0
        self._total_iters = 0

        self._run_training_iters(int(init_steps), recent_view=None)
        eval_metrics = self.evaluate()
        elapsed = time.perf_counter() - t0

        return StepMetrics(
            step=0,
            view_idx=self._active_views[-1],
            active_views=tuple(self._active_views),
            n_gaussians=eval_metrics.n_gaussians,
            eval_psnr=eval_metrics.psnr,
            eval_ssim=eval_metrics.ssim,
            step_time_s=elapsed,
            total_iters=self._total_iters,
        )

    def add_view_and_train(
        self,
        view_idx: int,
        steps: int = 40,
        evaluate: bool = True,
    ) -> StepMetrics:
        """Add ``view_idx`` to active views, train for ``steps`` iters, and optionally evaluate."""
        self._ensure_open()
        if not self._active_views:
            raise RuntimeError("Trainer must be reset() before calling add_view_and_train().")

        v = int(view_idx)
        self._validate_candidate(v)

        t0 = time.perf_counter()
        if v not in self._active_views:
            self._active_views.append(v)
        self._step += 1

        self._run_training_iters(int(steps), recent_view=v)

        if evaluate:
            eval_metrics = self.evaluate()
            n_gaussians = eval_metrics.n_gaussians
            eval_psnr = eval_metrics.psnr
            eval_ssim = eval_metrics.ssim
        else:
            self.pipeline.runtime.wait_for_idle()
            n_gaussians = self.pipeline.primitives.count()
            eval_psnr = 0.0
            eval_ssim = 0.0

        elapsed = time.perf_counter() - t0
        return StepMetrics(
            step=self._step,
            view_idx=v,
            active_views=tuple(self._active_views),
            n_gaussians=n_gaussians,
            eval_psnr=eval_psnr,
            eval_ssim=eval_ssim,
            step_time_s=elapsed,
            total_iters=self._total_iters,
        )

    def evaluate(self, eval_indices: list[int] | None = None) -> EvalMetrics:
        """Render held-out views and return mean per-image sRGB PSNR and SSIM."""
        self._ensure_open()
        t0 = time.perf_counter()
        self.pipeline.runtime.wait_for_idle()
        n_gaussians = self.pipeline.primitives.count()

        indices = self._default_eval_indices if eval_indices is None else tuple(int(i) for i in eval_indices)
        psnr_vals: list[float] = []
        ssim_vals: list[float] = []
        for cam_idx in indices:
            rendered = self.render_view(cam_idx)
            target = self.scene.targets_srgb[cam_idx][..., :3]
            psnr_vals.append(psnr_image(rendered, target))
            ssim_vals.append(ssim_image(rendered, target))

        mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else 0.0
        mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else 0.0
        return EvalMetrics(
            psnr=mean_psnr,
            ssim=mean_ssim,
            n_gaussians=n_gaussians,
            eval_time_s=time.perf_counter() - t0,
        )

    def render_view(self, cam_idx: int) -> np.ndarray:
        """Render ``cam_idx`` as an ``(H, W, 3)`` float32 sRGB array in ``[0, 1]``."""
        self._ensure_open()
        camera = self.scene.colmap.images[int(cam_idx)].camera
        self.pipeline.render(camera)
        img = np.clip(self.pipeline.read_output_image()[..., :3], 0.0, 1.0)
        return np.ascontiguousarray(img, dtype=np.float32)

    def get_active_gaussians_sample(
        self,
        max_points: int = 8192,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read back a deterministic subsample of active Gaussian ``(means_xyz, opacities)``.

        Strictly read-only over live GPU primitives (zero access to held-out eval views
        or uncaptured target RGBs).
        """
        self._ensure_open()
        self.pipeline.runtime.wait_for_idle()
        records = self.pipeline.primitives.read()
        n = int(records.shape[0])
        if n == 0 or max_points <= 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        if n > max_points:
            idx = np.linspace(0, n - 1, int(max_points), dtype=np.int64)
            records = records[idx]
        means = np.ascontiguousarray(records["mean"], dtype=np.float32)
        logits = np.clip(records["opacity"].astype(np.float32), -30.0, 30.0)
        opacities = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        return means, opacities

    def export_gaussians(self) -> np.ndarray:
        """Read back all live Gaussians as layout records
        (fields ``mean``, ``log_scale``, ``rot_quat`` (wxyz), ``opacity`` (logit), ``sh0``)."""
        self._ensure_open()
        self.pipeline.runtime.wait_for_idle()
        return self.pipeline.primitives.read()

    def export_sh_rest(self, n: int) -> np.ndarray | None:
        """``(n, rest_floats)`` higher-band SH colour coefficients (coefficient-major RGB)
        for the first ``n`` Gaussians, or ``None`` when the model has no SH bands above 0."""
        self._ensure_open()
        prims = self.pipeline.primitives
        if getattr(prims, "sh", None) is None or n <= 0:
            return None
        self.pipeline.runtime.wait_for_idle()
        return prims.read_features_rest(int(n))

    def close(self) -> None:
        """Release GPU resources; idempotent."""
        if self._closed:
            return
        self._closed = True
        logger = logging.getLogger(__name__)
        if self.pipeline is not None:
            try:
                self.pipeline.runtime.wait_for_idle()
            except RuntimeError as exc:
                logger.debug("wait_for_idle during close failed: %s", exc)
        self._target_textures.clear()
        self.pipeline = None  # type: ignore[assignment]
        if self._owns_device and self.device is not None:
            try:
                self.device.close()
            except RuntimeError as exc:
                logger.debug("device.close during close failed: %s", exc)
            self.device = None
