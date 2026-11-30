"""Unit and GPU integration tests for viewfinder_gs.core."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from viewfinder_gs.core import (
    EvalMetrics,
    GSTrainer,
    IncrementalGSTrainer,
    MockGSTrainer,
    SceneBundle,
    StepMetrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUCK_SCENE = REPO_ROOT / "datasets" / "tandt" / "truck"


def _farthest_diverse_candidates(scene: SceneBundle, start_cam: int, count: int) -> list[int]:
    """Greedily pick ``count`` spatially diverse candidate cameras starting from ``start_cam``."""
    selected = [start_cam]
    remaining = [c for c in scene.candidate_indices if c != start_cam]
    while len(selected) < count + 1 and remaining:
        dmat = scene.pairwise_normalized_distances[np.ix_(remaining, selected)]
        min_dists = dmat.min(axis=1)
        best_pos = int(np.argmax(min_dists))
        selected.append(remaining.pop(best_pos))
    return selected[1:]


def _clustered_candidates(scene: SceneBundle, start_cam: int, count: int) -> list[int]:
    """Pick ``count`` candidate cameras closest to ``start_cam``."""
    remaining = [c for c in scene.candidate_indices if c != start_cam]
    dists = scene.pairwise_normalized_distances[start_cam, remaining]
    order = np.argsort(dists)
    return [remaining[int(i)] for i in order[:count]]


@pytest.fixture(scope="module")
def truck_scene() -> SceneBundle:
    if not TRUCK_SCENE.is_dir():
        pytest.skip(f"Dataset not found at {TRUCK_SCENE}")
    return SceneBundle.load(TRUCK_SCENE, downsample=4, holdout_stride=8)


@pytest.fixture(scope="module")
def gpu_trainer(truck_scene: SceneBundle) -> IncrementalGSTrainer:
    trainer = IncrementalGSTrainer(
        truck_scene,
        max_splats=250_000,
        densify_mode="simple",
        sh_degree=0,
    )
    yield trainer
    trainer.close()


# ---------------------------------------------------------------------------
# SceneBundle tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_scene_bundle_split_and_targets(truck_scene: SceneBundle) -> None:
    assert truck_scene.name == "truck"
    assert truck_scene.n_cameras == 251
    assert truck_scene.n_candidates > 0
    assert truck_scene.n_eval > 0
    assert truck_scene.n_candidates + truck_scene.n_eval == truck_scene.n_cameras
    assert set(truck_scene.candidate_indices).isdisjoint(set(truck_scene.eval_indices))
    assert all(i % 8 == 0 for i in truck_scene.eval_indices)

    assert len(truck_scene.targets_srgb) == truck_scene.n_cameras
    sample = truck_scene.get_target_srgb(0)
    assert sample.shape == (truck_scene.height, truck_scene.width, 3)
    assert sample.dtype == np.float32
    assert float(sample.min()) >= 0.0 and float(sample.max()) <= 1.0

    # Copy must not alias internal arrays.
    pts_copy = truck_scene.initial_points_copy()
    pts_copy["means"][0, 0] += 999.0
    assert not np.isclose(
        pts_copy["means"][0, 0],
        truck_scene.colmap.initial_points["means"][0, 0],
    )


@pytest.mark.gpu
def test_scene_bundle_geometry(truck_scene: SceneBundle) -> None:
    n = truck_scene.n_cameras
    assert truck_scene.camera_centers.shape == (n, 3)
    assert truck_scene.normalized_positions.shape == (n, 3)
    assert truck_scene.look_dirs.shape == (n, 3)
    assert truck_scene.scene_extent > 0.0

    # Unit vectors.
    look_norms = np.linalg.norm(truck_scene.look_dirs, axis=1)
    assert np.allclose(look_norms, 1.0, atol=1e-5)
    right_norms = np.linalg.norm(truck_scene.camera_rights, axis=1)
    assert np.allclose(right_norms, 1.0, atol=1e-5)
    up_norms = np.linalg.norm(truck_scene.camera_ups, axis=1)
    assert np.allclose(up_norms, 1.0, atol=1e-5)

    # Normalized positions lie within radius 1.0 (extent = max_radius * 1.1).
    pos_norms = np.linalg.norm(truck_scene.normalized_positions, axis=1)
    assert float(pos_norms.max()) < 1.0

    # Pairwise distance & view-angle matrices are symmetric with zero diagonals.
    d = truck_scene.pairwise_distances
    dn = truck_scene.pairwise_normalized_distances
    ang = truck_scene.pairwise_view_angles
    assert d.shape == (n, n)
    assert dn.shape == (n, n)
    assert ang.shape == (n, n)
    assert np.allclose(d, d.T, atol=1e-5)
    assert np.allclose(ang, ang.T, atol=1e-5)
    assert np.allclose(np.diag(d), 0.0, atol=1e-6)
    assert np.allclose(np.diag(ang), 0.0, atol=1e-6)
    assert float(ang.min()) >= 0.0 and float(ang.max()) <= np.pi + 1e-5
    assert truck_scene.candidate_normalized_positions.shape == (truck_scene.n_candidates, 3)
    assert truck_scene.candidate_look_dirs.shape == (truck_scene.n_candidates, 3)


# ---------------------------------------------------------------------------
# MockGSTrainer tests
# ---------------------------------------------------------------------------


def test_mock_trainer_protocol_determinism_and_no_eval_leak(synthetic_scene: SceneBundle) -> None:
    trainer = MockGSTrainer(synthetic_scene, max_splats=250_000)
    assert isinstance(trainer, GSTrainer)

    start_cam = synthetic_scene.candidate_indices[0]
    next_cam = synthetic_scene.candidate_indices[10]

    # Rejects held-out eval cameras.
    with pytest.raises(ValueError, match="candidate"):
        trainer.reset([synthetic_scene.eval_indices[0]])

    m0_a = trainer.reset([start_cam], seed=7, init_steps=40)
    assert isinstance(m0_a, StepMetrics)
    assert m0_a.step == 0
    assert m0_a.active_views == (start_cam,)
    assert m0_a.total_iters == 40

    with pytest.raises(ValueError, match="candidate"):
        trainer.add_view_and_train(synthetic_scene.eval_indices[0])

    m1_a = trainer.add_view_and_train(next_cam, steps=40, evaluate=True)
    assert m1_a.step == 1
    assert m1_a.active_views == (start_cam, next_cam)
    assert m1_a.total_iters == 80

    # Deterministic reset reproduces identical metrics.
    m0_b = trainer.reset([start_cam], seed=7, init_steps=40)
    m1_b = trainer.add_view_and_train(next_cam, steps=40, evaluate=True)
    assert m0_a.eval_psnr == pytest.approx(m0_b.eval_psnr)
    assert m1_a.eval_psnr == pytest.approx(m1_b.eval_psnr)
    assert m1_a.eval_ssim == pytest.approx(m1_b.eval_ssim)
    assert m1_a.n_gaussians == m1_b.n_gaussians

    # evaluate=False skips eval cleanly.
    m2 = trainer.add_view_and_train(synthetic_scene.candidate_indices[20], steps=20, evaluate=False)
    assert m2.eval_psnr == 0.0
    assert m2.eval_ssim == 0.0
    ev = trainer.evaluate()
    assert isinstance(ev, EvalMetrics)
    assert ev.psnr > m1_b.eval_psnr

    # render_view returns valid HxWx3 float32 in [0, 1].
    img = trainer.render_view(synthetic_scene.eval_indices[0])
    assert img.shape == (synthetic_scene.height, synthetic_scene.width, 3)
    assert img.dtype == np.float32
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0

    trainer.close()


def test_mock_trainer_diverse_beats_clustered(synthetic_scene: SceneBundle) -> None:
    trainer = MockGSTrainer(synthetic_scene)
    start_cam = synthetic_scene.candidate_indices[0]
    diverse = _farthest_diverse_candidates(synthetic_scene, start_cam, count=10)
    clustered = _clustered_candidates(synthetic_scene, start_cam, count=10)

    m_init = trainer.reset([start_cam], seed=0, init_steps=40)
    for v in diverse:
        m_div = trainer.add_view_and_train(v, steps=40)

    trainer.reset([start_cam], seed=0, init_steps=40)
    for v in clustered:
        m_clu = trainer.add_view_and_train(v, steps=40)

    assert m_div.eval_psnr > m_init.eval_psnr + 3.0
    assert m_div.eval_psnr > m_clu.eval_psnr + 2.0
    trainer.close()


# ---------------------------------------------------------------------------
# Real GPU IncrementalGSTrainer integration tests (M5 Ultra / MoltenVK)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_trainer_deterministic_reset(
    truck_scene: SceneBundle,
    gpu_trainer: IncrementalGSTrainer,
) -> None:
    assert isinstance(gpu_trainer, GSTrainer)
    start_cam = truck_scene.candidate_indices[0]

    # Rejects held-out eval cameras.
    with pytest.raises(ValueError, match="candidate"):
        gpu_trainer.reset([truck_scene.eval_indices[0]])

    m0_a = gpu_trainer.reset([start_cam], seed=42, init_steps=40)
    img_a = gpu_trainer.render_view(truck_scene.eval_indices[0])

    # Perturb GPU state with several training steps on extra views.
    for v in _farthest_diverse_candidates(truck_scene, start_cam, count=3):
        gpu_trainer.add_view_and_train(v, steps=40, evaluate=False)

    # Reset again with the same seed and verify clean, deterministic restoration.
    m0_b = gpu_trainer.reset([start_cam], seed=42, init_steps=40)
    img_b = gpu_trainer.render_view(truck_scene.eval_indices[0])

    assert m0_a.n_gaussians == m0_b.n_gaussians
    assert m0_a.total_iters == m0_b.total_iters == 40
    assert abs(m0_a.eval_psnr - m0_b.eval_psnr) < 0.05
    assert abs(m0_a.eval_ssim - m0_b.eval_ssim) < 1e-3
    assert float(np.max(np.abs(img_a - img_b))) < 5e-3

    print(
        f"\n[bench:reset] truck@{truck_scene.width}x{truck_scene.height}: "
        f"reset_a={m0_a.step_time_s:.3f}s reset_b={m0_b.step_time_s:.3f}s "
        f"psnr={m0_a.eval_psnr:.2f}/{m0_b.eval_psnr:.2f} dB n_g={m0_a.n_gaussians}"
    )


@pytest.mark.gpu
def test_gpu_trainer_psnr_rises_and_render_valid(
    truck_scene: SceneBundle,
    gpu_trainer: IncrementalGSTrainer,
) -> None:
    start_cam = truck_scene.candidate_indices[0]
    diverse = _farthest_diverse_candidates(truck_scene, start_cam, count=8)

    m0 = gpu_trainer.reset([start_cam], seed=0, init_steps=40)
    step_metrics: list[StepMetrics] = [m0]
    for v in diverse:
        step_metrics.append(gpu_trainer.add_view_and_train(v, steps=40, evaluate=True))

    final = step_metrics[-1]
    assert final.step == len(diverse)
    assert len(final.active_views) == len(diverse) + 1
    assert final.total_iters == 40 * (len(diverse) + 1)
    assert final.eval_psnr > m0.eval_psnr + 1.5, (
        f"Expected PSNR to rise substantially: init={m0.eval_psnr:.2f} dB, final={final.eval_psnr:.2f} dB"
    )
    assert final.eval_ssim > m0.eval_ssim

    # Verify render_view produces valid HxWx3 float32 image in [0, 1].
    rendered = gpu_trainer.render_view(truck_scene.eval_indices[0])
    assert rendered.shape == (truck_scene.height, truck_scene.width, 3)
    assert rendered.dtype == np.float32
    assert np.all(np.isfinite(rendered))
    assert float(rendered.min()) >= 0.0 and float(rendered.max()) <= 1.0
    assert float(rendered.std()) > 0.01

    step_times = [m.step_time_s for m in step_metrics[1:]]
    mean_step = float(np.mean(step_times))
    print(
        f"\n[bench:incremental] truck@{truck_scene.width}x{truck_scene.height}: "
        f"reset={m0.step_time_s:.3f}s, mean_step(40 iters+eval)={mean_step:.3f}s, "
        f"psnr: {m0.eval_psnr:.2f} -> {final.eval_psnr:.2f} dB "
        f"(+{final.eval_psnr - m0.eval_psnr:.2f} dB), "
        f"ssim: {m0.eval_ssim:.4f} -> {final.eval_ssim:.4f}, "
        f"n_g: {m0.n_gaussians} -> {final.n_gaussians}"
    )


@pytest.mark.gpu
def test_gpu_trainer_random_cloud_zero_prior_determinism_and_gain(
    truck_scene: SceneBundle,
    gpu_trainer: IncrementalGSTrainer,
) -> None:
    """Verify strict zero-prior random_cloud init: determinism, zero COLMAP leakage, and PSNR gain."""
    # Reuse the module-scoped Vulkan device & Slang sessions so shader compilation is instant.
    trainer = IncrementalGSTrainer(
        truck_scene,
        max_splats=200_000,
        init_mode="random_cloud",
        init_num_points=15_000,
        sh_degree=1,
        eval_subsample=8,
        device=gpu_trainer.device,
        slang_sessions=gpu_trainer.slang_sessions,
    )
    try:
        # 1. Zero COLMAP color/position leakage & strict seeding determinism.
        cloud_a = trainer._build_random_cloud(seed=123)
        cloud_b = trainer._build_random_cloud(seed=123)
        cloud_c = trainer._build_random_cloud(seed=456)

        assert cloud_a["means"].shape == (15_000, 3)
        assert np.array_equal(cloud_a["means"], cloud_b["means"])
        assert not np.allclose(cloud_a["means"], cloud_c["means"])
        # Neutral gray (0.5, 0.5, 0.5) => SH0 DC color_logits strictly all zeros.
        assert np.all(cloud_a["color_logits"] == 0.0)
        assert np.allclose(cloud_a["opacities"], 0.1, atol=1e-6)
        # Strictly bounded around scene_center using only scene_extent.
        offsets = np.abs(cloud_a["means"] - truck_scene.scene_center[None, :])
        assert float(offsets.max()) <= 2.5 * truck_scene.scene_extent + 1e-4
        # Must not equal COLMAP sparse points.
        colmap_means = truck_scene.colmap.initial_points["means"][:15_000]
        assert not np.allclose(cloud_a["means"], colmap_means)

        # 2. Deterministic reset on GPU.
        start_cam = truck_scene.candidate_indices[0]
        m0_a = trainer.reset([start_cam], seed=7, init_steps=40)
        img_a = trainer.render_view(truck_scene.eval_indices[0])

        diverse = _farthest_diverse_candidates(truck_scene, start_cam, count=8)
        for v in diverse[:2]:
            trainer.add_view_and_train(v, steps=40, evaluate=False)

        m0_b = trainer.reset([start_cam], seed=7, init_steps=40)
        img_b = trainer.render_view(truck_scene.eval_indices[0])

        assert m0_a.n_gaussians == m0_b.n_gaussians == 15_000
        assert abs(m0_a.eval_psnr - m0_b.eval_psnr) < 0.05
        assert float(np.max(np.abs(img_a - img_b))) < 5e-3
        # Unspoiled zero-prior start should be genuinely low PSNR (< 13.5 dB).
        assert 6.0 < m0_b.eval_psnr < 13.5

        # 3. Clear PSNR and SSIM gain as diverse views are added.
        final = m0_b
        for v in diverse:
            final = trainer.add_view_and_train(v, steps=60, evaluate=True)
        assert final.eval_psnr > m0_b.eval_psnr + 2.0, (
            f"Expected clear zero-prior PSNR gain: init={m0_b.eval_psnr:.2f}, final={final.eval_psnr:.2f}"
        )
        assert final.eval_ssim > m0_b.eval_ssim
    finally:
        trainer.close()
