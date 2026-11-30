"""Tests for visibility features, UncertaintyHeuristicPolicy, and AttentionPointerNet PPO."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.conftest import make_synthetic_scene
from viewfinder_gs.core import (
    RECON_FEATURE_DIM,
    IncrementalGSTrainer,
    MockGSTrainer,
    SceneBundle,
    compute_candidate_visibility_features,
)
from viewfinder_gs.env import (
    CANDIDATE_FEATURE_DIM,
    CANDIDATE_FEATURE_DIM_RECON,
    GLOBAL_STATE_DIM,
    AttentionPointerNet,
    AttentionPointerPolicy,
    AttentionPPOTrainer,
    BasePolicy,
    PPOConfig,
    UncertaintyHeuristicPolicy,
    ViewfinderEnv,
    make_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUCK_DIR = REPO_ROOT / "datasets" / "tandt" / "truck"
TRAIN_DIR = REPO_ROOT / "datasets" / "tandt" / "train"


@pytest.fixture(scope="module")
def truck_scene_no_img() -> SceneBundle:
    if TRUCK_DIR.exists():
        try:
            return SceneBundle.load(TRUCK_DIR, downsample=4, load_images=False)
        except ImportError:
            pass
    return make_synthetic_scene(name="synthetic_truck", n_cameras=152, seed=0, with_images=False)


@pytest.fixture(scope="module")
def train_scene_no_img() -> SceneBundle:
    if TRAIN_DIR.exists():
        try:
            return SceneBundle.load(TRAIN_DIR, downsample=4, load_images=False)
        except ImportError:
            pass
    return make_synthetic_scene(name="synthetic_train", n_cameras=176, seed=1, with_images=False)


@pytest.mark.parametrize("feat_dim", [CANDIDATE_FEATURE_DIM, CANDIDATE_FEATURE_DIM_RECON])
def test_attention_pointer_net_exact_permutation_equivariance(feat_dim: int) -> None:
    """Permuting candidate rows must permute action probs identically and keep V(s) invariant."""
    torch.manual_seed(42)
    net = AttentionPointerNet(
        feat_dim=feat_dim,
        global_dim=GLOBAL_STATE_DIM,
        d_model=64,
        n_heads=4,
        n_layers=2,
    )
    net.eval()

    rng = np.random.default_rng(7)
    n = 37
    cand = rng.normal(size=(n, feat_dim)).astype(np.float32)
    glob = rng.normal(size=(GLOBAL_STATE_DIM,)).astype(np.float32)
    mask = np.ones(n, dtype=bool)
    mask[[0, 5, 11, 23, 31]] = False

    policy = AttentionPointerPolicy.from_model(net, deterministic=True)
    obs = {"candidate_features": cand, "global_state": glob, "action_mask": mask.astype(np.int8)}
    probs_orig, val_orig = policy.predict_distribution(obs, mask)

    assert probs_orig.shape == (n,)
    assert np.isclose(float(probs_orig.sum()), 1.0, atol=1e-5)
    assert np.all(probs_orig[~mask] < 1e-6)

    for trial in range(3):
        perm = rng.permutation(n)
        cand_p = cand[perm]
        mask_p = mask[perm]
        obs_p = {
            "candidate_features": cand_p,
            "global_state": glob,
            "action_mask": mask_p.astype(np.int8),
        }
        probs_perm, val_perm = policy.predict_distribution(obs_p, mask_p)

        np.testing.assert_allclose(
            probs_perm,
            probs_orig[perm],
            atol=1e-4,
            rtol=1e-4,
            err_msg=f"Action probabilities broke permutation equivariance on trial {trial}",
        )
        assert abs(val_perm - val_orig) < 1e-4, (
            f"Value estimate broke permutation invariance: {val_orig} vs {val_perm}"
        )


def test_attention_zero_shot_variable_n_transfer(
    truck_scene_no_img: SceneBundle,
    train_scene_no_img: SceneBundle,
    tmp_path: Path,
) -> None:
    """Checkpoint trained on truck (N=219) runs zero-shot on train (N=263) and synthetic ring (N=24)."""
    truck_env = ViewfinderEnv(
        scene=truck_scene_no_img,
        backend="mock",
        budget=5,
        include_recon_features=True,
    )
    assert truck_env.n_candidates != train_scene_no_img.n_candidates
    assert truck_env.observation_space["candidate_features"].shape == (
        truck_env.n_candidates,
        CANDIDATE_FEATURE_DIM_RECON,
    )

    cfg = PPOConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        n_steps=20,
        batch_size=10,
        n_epochs=2,
        seed=0,
    )
    trainer = AttentionPPOTrainer(feat_dim=truck_env.candidate_feature_dim, config=cfg)
    history = trainer.train(truck_env, total_timesteps=40)
    assert len(history) >= 2

    # Fine-tune smoke test
    ft_hist = trainer.finetune(truck_env, n_episodes=2, lr=1e-4, n_epochs=2)
    assert len(ft_hist) >= 1

    ckpt = tmp_path / "attn_truck.pt"
    trainer.save(ckpt, metadata={"scene": "truck", "n_candidates": truck_env.n_candidates})
    assert ckpt.exists()

    # Reload via make_policy("attention:<path.pt>")
    policy = make_policy(f"attention:{ckpt}")
    assert isinstance(policy, AttentionPointerPolicy)
    assert isinstance(policy, BasePolicy)

    # 1. Zero-shot on unseen scene `train` (different N=263, F=14)
    train_env = ViewfinderEnv(
        scene=train_scene_no_img,
        backend="mock",
        budget=5,
        include_recon_features=True,
    )
    obs, _ = train_env.reset(seed=1)
    for _ in range(5):
        mask = train_env.action_masks()
        act = policy.select_action(obs, mask)
        assert 0 <= act < train_env.n_candidates
        assert mask[act]
        obs, _, terminated, _, _ = train_env.step(act)
    assert terminated

    # 2. Zero-shot on synthetic ring (N=24) with F=10 (simulating LiveAdapter without recon features)
    rng = np.random.default_rng(123)
    n_ring = 24
    ring_obs = {
        "candidate_features": rng.uniform(-1.0, 1.0, size=(n_ring, CANDIDATE_FEATURE_DIM)).astype(
            np.float32
        ),
        "global_state": rng.uniform(0.0, 1.0, size=(GLOBAL_STATE_DIM,)).astype(np.float32),
        "action_mask": np.ones(n_ring, dtype=np.int8),
    }
    ring_mask = np.ones(n_ring, dtype=bool)
    ring_mask[[0, 12]] = False
    ring_act = policy.select_action(ring_obs, ring_mask)
    assert 0 <= ring_act < n_ring
    assert ring_mask[ring_act]

    # 3. Reload trainer round-trip produces identical predictions
    reloaded_trainer = AttentionPPOTrainer.load(ckpt)
    p1, v1 = policy.predict_distribution(ring_obs, ring_mask)
    p2, v2 = reloaded_trainer.to_policy().predict_distribution(ring_obs, ring_mask)
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    assert abs(v1 - v2) < 1e-6


def test_visibility_features_mock_zero_leakage_and_latency(
    truck_scene_no_img: SceneBundle,
) -> None:
    """Verify visibility features on MockGSTrainer: zero NaNs, [0,1] bounds, fast, zero target leakage."""
    # targets_srgb is empty (load_images=False), proving zero target/eval RGB access.
    assert len(truck_scene_no_img.targets_srgb) == 0

    mock_trainer = MockGSTrainer(truck_scene_no_img)
    mock_trainer.reset([truck_scene_no_img.candidate_indices[0]], seed=0, init_steps=20)
    means, opacities = mock_trainer.get_active_gaussians_sample(max_points=4096)
    assert means.ndim == 2 and means.shape[1] == 3
    assert opacities.shape == (means.shape[0],)
    assert means.shape[0] <= 4096
    assert np.all(np.isfinite(means)) and np.all(np.isfinite(opacities))
    assert float(opacities.min()) >= 0.0 and float(opacities.max()) <= 1.0

    # Warm up + measure latency
    _ = compute_candidate_visibility_features(
        truck_scene_no_img,
        truck_scene_no_img.candidate_indices,
        mock_trainer.active_views,
        means,
        opacities,
    )
    t0 = time.perf_counter()
    feats_1 = compute_candidate_visibility_features(
        truck_scene_no_img,
        truck_scene_no_img.candidate_indices,
        mock_trainer.active_views,
        means,
        opacities,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert feats_1.shape == (truck_scene_no_img.n_candidates, RECON_FEATURE_DIM)
    assert feats_1.dtype == np.float32
    assert np.all(np.isfinite(feats_1))
    assert float(feats_1.min()) >= 0.0 and float(feats_1.max()) <= 1.0
    assert elapsed_ms < 50.0, f"Visibility computation too slow: {elapsed_ms:.1f} ms"

    # Adding diverse views should change visibility features (e.g. reduce novel_surface_vis / low_opacity)
    for idx in [20, 60, 120]:
        mock_trainer.add_view_and_train(
            truck_scene_no_img.candidate_indices[idx], steps=30, evaluate=False
        )
    means_2, opacities_2 = mock_trainer.get_active_gaussians_sample(max_points=4096)
    feats_2 = compute_candidate_visibility_features(
        truck_scene_no_img,
        truck_scene_no_img.candidate_indices,
        mock_trainer.active_views,
        means_2,
        opacities_2,
    )
    assert not np.allclose(feats_1, feats_2)
    mock_trainer.close()


def test_uncertainty_heuristic_policy_both_feature_modes(
    truck_scene_no_img: SceneBundle,
) -> None:
    """UncertaintyHeuristicPolicy works with both F=10 and F=14 observations."""
    policy = make_policy("uncertainty")
    assert isinstance(policy, UncertaintyHeuristicPolicy)
    assert isinstance(policy, BasePolicy)

    for include_recon in (False, True):
        env = ViewfinderEnv(
            scene=truck_scene_no_img,
            backend="mock",
            budget=4,
            include_recon_features=include_recon,
        )
        obs, _ = env.reset(seed=0)
        expected_dim = CANDIDATE_FEATURE_DIM_RECON if include_recon else CANDIDATE_FEATURE_DIM
        assert obs["candidate_features"].shape == (env.n_candidates, expected_dim)
        policy.reset(seed=0)
        for _ in range(4):
            mask = env.action_masks()
            act = policy.select_action(obs, mask)
            assert mask[act]
            obs, _, terminated, _, _ = env.step(act)
        assert terminated
        env.close()


@pytest.mark.gpu
def test_visibility_features_real_perfgs_gpu() -> None:
    """Real GPU integration test: get_active_gaussians_sample + visibility on IncrementalGSTrainer."""
    if not TRUCK_DIR.exists():
        pytest.skip(f"Dataset not found at {TRUCK_DIR}")

    scene = SceneBundle.load(TRUCK_DIR, downsample=4, load_images=True)
    trainer = IncrementalGSTrainer(scene, max_splats=200_000, eval_subsample=4)
    try:
        trainer.reset([scene.candidate_indices[0]], seed=0, init_steps=20)
        means, opacities = trainer.get_active_gaussians_sample(max_points=4096)
        assert means.ndim == 2 and means.shape[1] == 3
        assert means.shape[0] > 0 and means.shape[0] <= 4096
        assert opacities.shape == (means.shape[0],)
        assert np.all(np.isfinite(means)) and np.all(np.isfinite(opacities))
        assert float(opacities.min()) >= 0.0 and float(opacities.max()) <= 1.0

        t0 = time.perf_counter()
        vis = compute_candidate_visibility_features(
            scene,
            scene.candidate_indices,
            trainer.active_views,
            means,
            opacities,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert vis.shape == (scene.n_candidates, RECON_FEATURE_DIM)
        assert np.all(np.isfinite(vis))
        assert float(vis.min()) >= 0.0 and float(vis.max()) <= 1.0
        assert float(vis[:, 0].max()) > 0.05  # frustum_density non-trivial
        assert elapsed_ms < 50.0, f"GPU visibility features too slow: {elapsed_ms:.1f} ms"
        print(f"\n[perf-gs visibility] M={means.shape[0]} splats, N={scene.n_candidates} cands: {elapsed_ms:.2f} ms")
    finally:
        trainer.close()
