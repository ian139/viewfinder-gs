"""Tests for zero-leakage render probing, VisualPointerNet, VisualPPOTrainer, and ViewfinderEnv visual probes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.conftest import make_synthetic_scene
from viewfinder_gs.core import (
    VISUAL_STAT_BLUR,
    VISUAL_STAT_DIM,
    VISUAL_STAT_EDGE_SPARSITY,
    VISUAL_STAT_GRAY_HOLE,
    VISUAL_STAT_LOCAL_VAR_INV,
    IncrementalGSTrainer,
    SceneBundle,
    compute_render_quality_stats,
    probe_candidate_renders,
)
from viewfinder_gs.env import (
    CANDIDATE_FEATURE_DIM_RECON,
    GLOBAL_STATE_DIM,
    CoverageHeuristicPolicy,
    ViewfinderEnv,
    VisualPointerNet,
    VisualPointerPolicy,
    VisualPPOConfig,
    VisualPPOTrainer,
    make_policy,
)

TRUCK_DIR = Path("datasets/tandt/truck")
TRAIN_DIR = Path("datasets/tandt/train")


class _LeakCheckTrainer:
    """Minimal trainer double that records every rendered camera index and forbids target access."""

    def __init__(self, n_cams: int, height: int = 72, width: int = 128) -> None:
        self.rendered_cams: list[int] = []
        self._h = height
        self._w = width
        self._n_cams = n_cams

    def render_view(self, cam_idx: int) -> np.ndarray:
        self.rendered_cams.append(int(cam_idx))
        rng = np.random.default_rng(int(cam_idx) + 123)
        return rng.uniform(0.0, 1.0, size=(self._h, self._w, 3)).astype(np.float32)


class _StrictNoTargetScene:
    """Scene stub that raises if anything touches `targets_srgb` or `eval_indices`."""

    @property
    def targets_srgb(self) -> Any:
        raise AssertionError("Zero-leakage violation: render_probe accessed targets_srgb!")

    @property
    def eval_indices(self) -> Any:
        raise AssertionError("Zero-leakage violation: render_probe accessed eval_indices!")


def test_render_quality_stats_discriminate_flat_gray_vs_textured() -> None:
    gray_flat = np.full((36, 64, 3), 0.5, dtype=np.float32)
    black_hole = np.zeros((36, 64, 3), dtype=np.float32)

    # Sharp checkerboard + color texture
    yy, xx = np.meshgrid(np.arange(36), np.arange(64), indexing="ij")
    checker = (((yy // 2) + (xx // 2)) % 2).astype(np.float32)
    textured = np.stack(
        [
            0.15 + 0.80 * checker,
            0.20 + 0.65 * (1.0 - checker),
            0.10 + 0.70 * ((yy % 3 == 0).astype(np.float32)),
        ],
        axis=-1,
    )

    s_gray = compute_render_quality_stats(gray_flat)
    s_black = compute_render_quality_stats(black_hole)
    s_tex = compute_render_quality_stats(textured)

    for s in (s_gray, s_black, s_tex):
        assert s.shape == (VISUAL_STAT_DIM,)
        assert s.dtype == np.float32
        assert np.all(np.isfinite(s))
        assert np.all((s >= 0.0) & (s <= 1.0))

    assert s_gray[VISUAL_STAT_BLUR] > s_tex[VISUAL_STAT_BLUR] + 0.5
    assert s_gray[VISUAL_STAT_GRAY_HOLE] > 0.99
    assert s_black[VISUAL_STAT_GRAY_HOLE] > 0.99
    assert s_tex[VISUAL_STAT_GRAY_HOLE] < 0.05
    assert s_gray[VISUAL_STAT_LOCAL_VAR_INV] > s_tex[VISUAL_STAT_LOCAL_VAR_INV] + 0.5
    assert s_gray[VISUAL_STAT_EDGE_SPARSITY] > s_tex[VISUAL_STAT_EDGE_SPARSITY] + 0.5


def test_render_probe_zero_leakage_and_padding() -> None:
    n_cand = 20
    candidate_indices = [i * 2 + 1 for i in range(n_cand)]  # all odd cam IDs; even are "eval"
    eval_set = {i * 2 for i in range(n_cand)}

    rng = np.random.default_rng(7)
    feats = rng.uniform(0.0, 1.0, size=(n_cand, CANDIDATE_FEATURE_DIM_RECON)).astype(np.float32)
    action_mask = np.ones(n_cand, dtype=bool)
    action_mask[:4] = False  # 4 already captured

    trainer = _LeakCheckTrainer(n_cams=45)
    scene = _StrictNoTargetScene()

    res = probe_candidate_renders(
        trainer,  # type: ignore[arg-type]
        scene,  # type: ignore[arg-type]
        candidate_indices,
        action_mask,
        feats,
        probe_k=10,
        height=36,
        width=64,
    )

    assert res.probe_indices.shape == (10,)
    assert res.probe_images.shape == (10, 3, 36, 64)
    assert res.probe_stats.shape == (n_cand, VISUAL_STAT_DIM)
    assert res.probe_mask.shape == (n_cand,)
    assert int(res.probe_mask.sum()) == 10
    assert len(trainer.rendered_cams) == 10

    # Zero eval or already-captured cameras rendered
    for cam in trainer.rendered_cams:
        assert cam not in eval_set
    for local_idx in res.probe_indices:
        assert local_idx >= 4
        assert action_mask[local_idx]
        assert res.probe_mask[local_idx]

    # When fewer uncaptured views than probe_k remain, unused slots are padded with -1
    sparse_mask = np.zeros(n_cand, dtype=bool)
    sparse_mask[[5, 12, 18]] = True
    res_sparse = probe_candidate_renders(
        trainer,  # type: ignore[arg-type]
        scene,  # type: ignore[arg-type]
        candidate_indices,
        sparse_mask,
        feats,
        probe_k=8,
        height=36,
        width=64,
    )
    assert res_sparse.probe_indices.shape == (8,)
    assert int((res_sparse.probe_indices >= 0).sum()) == 3
    assert np.all(res_sparse.probe_indices[3:] == -1)
    assert np.all(res_sparse.probe_images[3:] == 0.0)
    assert int(res_sparse.probe_mask.sum()) == 3


def test_visual_pointer_net_permutation_equivariance() -> None:
    torch.manual_seed(42)
    net = VisualPointerNet(
        feat_dim=CANDIDATE_FEATURE_DIM_RECON,
        global_dim=GLOBAL_STATE_DIM,
        visual_stat_dim=VISUAL_STAT_DIM,
        d_vis=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
    )
    net.eval()

    b, n, k = 2, 37, 8
    cand = torch.randn(b, n, CANDIDATE_FEATURE_DIM_RECON)
    glob = torch.randn(b, GLOBAL_STATE_DIM)
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[:, :5] = False
    probe_imgs = torch.rand(b, k, 3, 36, 64)
    probe_idx = torch.tensor(
        [
            [5, 8, 12, 19, 23, 29, 31, -1],
            [6, 10, 14, 18, 22, 26, 30, 35],
        ],
        dtype=torch.long,
    )
    probe_stats = torch.zeros(b, n, VISUAL_STAT_DIM)
    for bi in range(b):
        for slot in range(k):
            idx = int(probe_idx[bi, slot].item())
            if idx >= 0:
                probe_stats[bi, idx] = torch.rand(VISUAL_STAT_DIM)

    with torch.no_grad():
        logits_orig, val_orig = net(
            cand,
            glob,
            mask,
            probe_images=probe_imgs,
            probe_indices=probe_idx,
            probe_stats=probe_stats,
        )

    # Permute candidate ordering AND shuffle probe slot order
    perm = torch.randperm(n)
    inv_perm = torch.argsort(perm)
    slot_perm = torch.randperm(k)

    cand_p = cand[:, perm]
    mask_p = mask[:, perm]
    stats_p = probe_stats[:, perm]
    imgs_p = probe_imgs[:, slot_perm]
    idx_remapped = torch.where(probe_idx >= 0, inv_perm[probe_idx.clamp(min=0)], probe_idx)
    idx_p = idx_remapped[:, slot_perm]

    with torch.no_grad():
        logits_perm, val_perm = net(
            cand_p,
            glob,
            mask_p,
            probe_images=imgs_p,
            probe_indices=idx_p,
            probe_stats=stats_p,
        )

    torch.testing.assert_close(logits_perm, logits_orig[:, perm], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(val_perm, val_orig, atol=1e-4, rtol=1e-4)


def test_visual_pointer_net_variable_n_and_pure_pose_fallback() -> None:
    torch.manual_seed(0)
    model = VisualPointerNet(feat_dim=CANDIDATE_FEATURE_DIM_RECON)
    policy = VisualPointerPolicy.from_model(model, deterministic=True)
    rng = np.random.default_rng(11)

    for n in (219, 263, 24):
        mask = np.ones(n, dtype=bool)
        mask[:3] = False
        cand = rng.standard_normal((n, CANDIDATE_FEATURE_DIM_RECON)).astype(np.float32)
        glob = rng.standard_normal((GLOBAL_STATE_DIM,)).astype(np.float32)

        # With visual probes
        k = min(12, n - 3)
        p_idx = np.arange(3, 3 + k, dtype=np.int64)
        p_imgs = rng.uniform(0.0, 1.0, size=(k, 3, 36, 64)).astype(np.float32)
        p_stats = np.zeros((n, VISUAL_STAT_DIM), dtype=np.float32)
        p_stats[p_idx] = rng.uniform(0.0, 1.0, size=(k, VISUAL_STAT_DIM)).astype(np.float32)
        obs_vis = {
            "candidate_features": cand,
            "global_state": glob,
            "action_mask": mask.astype(np.int8),
            "probe_images": p_imgs,
            "probe_indices": p_idx,
            "probe_stats": p_stats,
        }
        probs_vis, val_vis = policy.predict_distribution(obs_vis, mask)
        act_vis = policy.select_action(obs_vis, mask)
        assert probs_vis.shape == (n,)
        assert np.isfinite(val_vis)
        assert mask[act_vis]
        assert np.isclose(float(probs_vis.sum()), 1.0, atol=1e-4)
        assert float(probs_vis[~mask].max()) < 1e-6

        # Pure-pose fallback (no probe keys in obs, as in pure-pose LiveAdapter)
        obs_pose = {
            "candidate_features": cand,
            "global_state": glob,
            "action_mask": mask.astype(np.int8),
        }
        probs_pose, val_pose = policy.predict_distribution(obs_pose, mask)
        act_pose = policy.select_action(obs_pose, mask)
        assert probs_pose.shape == (n,)
        assert np.isfinite(val_pose)
        assert mask[act_pose]
        # Visual inputs should actually influence the logits/distribution & value
        assert float(np.max(np.abs(probs_vis - probs_pose))) > 1e-6
        assert abs(val_vis - val_pose) > 1e-4


def test_viewfinder_env_opt_in_visual_probes_mock(synthetic_scene: SceneBundle) -> None:
    scene = synthetic_scene

    # Default include_visual_probes=False stays backward compatible
    env_default = ViewfinderEnv(scene=scene, backend="mock", budget=3)
    obs_def, _ = env_default.reset(seed=0)
    assert set(obs_def.keys()) == {"candidate_features", "global_state", "action_mask"}
    assert env_default.observation_space.contains(obs_def)
    env_default.close()

    # Opt-in include_visual_probes=True
    env_vis = ViewfinderEnv(
        scene=scene,
        backend="mock",
        budget=3,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=10,
        visual_probe_size=(36, 64),
    )
    obs, _ = env_vis.reset(seed=0)
    assert env_vis.observation_space.contains(obs)
    assert obs["probe_images"].shape == (10, 3, 36, 64)
    assert obs["probe_indices"].shape == (10,)
    assert obs["probe_stats"].shape == (scene.n_candidates, VISUAL_STAT_DIM)
    assert obs["probe_mask"].shape == (scene.n_candidates,)
    assert int(obs["probe_mask"].sum()) == 10

    policy = CoverageHeuristicPolicy()
    for _ in range(3):
        act = policy.select_action(obs, env_vis.action_masks())
        obs, _, terminated, _, _ = env_vis.step(act)
        assert env_vis.observation_space.contains(obs)
    assert terminated
    env_vis.close()


def test_visual_ppo_trainer_multiscene_bc_ppo_save_load(tmp_path: Path) -> None:
    scene_a = make_synthetic_scene(name="synth_a", n_cameras=32, seed=0, with_images=False)
    scene_b = make_synthetic_scene(name="synth_b", n_cameras=48, seed=1, with_images=False)
    assert scene_a.n_candidates != scene_b.n_candidates

    env_a = ViewfinderEnv(
        scene=scene_a,
        backend="mock",
        budget=4,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=8,
    )
    env_b = ViewfinderEnv(
        scene=scene_b,
        backend="mock",
        budget=4,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=8,
    )
    try:
        cfg = VisualPPOConfig(
            d_vis=16,
            d_model=32,
            n_heads=4,
            n_layers=1,
            n_steps=8,
            batch_size=4,
            n_epochs=2,
            seed=3,
        )
        trainer = VisualPPOTrainer(feat_dim=env_a.candidate_feature_dim, config=cfg)

        bc_stats = trainer.behavior_clone_multi_scene(
            [env_a, env_b],
            CoverageHeuristicPolicy(),
            n_episodes=4,
            n_epochs=3,
            batch_size=4,
        )
        assert bc_stats["bc_loss"] >= 0.0

        hist = trainer.train_multi_scene([env_a, env_b], total_timesteps=16)
        assert len(hist) >= 1

        ft_hist = trainer.finetune_multi_scene([env_a, env_b], n_episodes=2, update_every_episodes=2)
        assert len(ft_hist) == 1

        ckpt_path = tmp_path / "visual_multiscene.pt"
        trainer.save(
            ckpt_path,
            metadata={
                "train_scenes": [scene_a.name, scene_b.name],
                "travel_cost": 0.0,
                "init_mode": "random_cloud",
            },
        )

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert payload["format_version"] == 2
        assert payload["arch"] == "visual_pointer"
        assert isinstance(payload["arch_config"], dict)
        assert payload["metadata"]["train_scenes"] == [scene_a.name, scene_b.name]

        # Round-trip via VisualPPOTrainer.load and make_policy("visual:...")
        reloaded_trainer = VisualPPOTrainer.load(ckpt_path)
        policy_from_make = make_policy(f"visual:{ckpt_path}", seed=0)
        assert isinstance(policy_from_make, VisualPointerPolicy)
        assert policy_from_make.name == "visual:visual_multiscene"

        obs_b, _ = env_b.reset(seed=9)
        mask_b = env_b.action_masks()
        probs_orig, val_orig = trainer.to_policy().predict_distribution(obs_b, mask_b)
        probs_load, val_load = reloaded_trainer.to_policy().predict_distribution(obs_b, mask_b)
        probs_make, val_make = policy_from_make.predict_distribution(obs_b, mask_b)

        np.testing.assert_allclose(probs_orig, probs_load, atol=1e-5)
        np.testing.assert_allclose(probs_orig, probs_make, atol=1e-5)
        assert np.isclose(val_orig, val_load, atol=1e-5)
        assert np.isclose(val_orig, val_make, atol=1e-5)
    finally:
        env_a.close()
        env_b.close()


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_DIR.exists(), reason="datasets/tandt/truck not available")
def test_viewfinder_env_visual_probes_real_perfgs() -> None:
    scene = SceneBundle.load(TRUCK_DIR, downsample=4, load_images=True)
    trainer = IncrementalGSTrainer(
        scene,
        max_splats=100_000,
        init_mode="random_cloud",
        sh_degree=1,
        eval_subsample=4,
    )
    env = ViewfinderEnv(
        scene=scene,
        trainer=trainer,
        backend="perf-gs",
        budget=2,
        steps_per_view=10,
        init_steps=10,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=12,
        visual_probe_size=(36, 64),
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs["probe_images"].shape == (12, 3, 36, 64)
        assert int(obs["probe_mask"].sum()) == 12

        # Measure standalone render probe latency on real GPU
        t0 = time.perf_counter()
        res = probe_candidate_renders(
            trainer,
            scene,
            env.candidate_indices,
            env.action_masks(),
            obs["candidate_features"],
            probe_k=12,
            height=36,
            width=64,
        )
        probe_ms = (time.perf_counter() - t0) * 1000.0
        assert res.probe_images.shape == (12, 3, 36, 64)
        assert probe_ms < 2000.0  # Generous CI guard; typically < 50ms on M5 Ultra

        policy = VisualPointerPolicy.from_model(
            VisualPointerNet(feat_dim=env.candidate_feature_dim),
            deterministic=True,
        )
        act = policy.select_action(obs, env.action_masks())
        obs2, _, _, _, _ = env.step(act)
        assert env.observation_space.contains(obs2)
    finally:
        env.close()
        trainer.close()
