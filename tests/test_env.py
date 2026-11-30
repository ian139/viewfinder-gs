"""Unit and integration tests for `viewfinder_gs.env`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from tests.conftest import make_synthetic_scene
from viewfinder_gs.core import MockGSTrainer, SceneBundle
from viewfinder_gs.env import (
    CANDIDATE_FEATURE_DIM,
    FEAT_CAPTURED,
    FEAT_DIST_FROM_LAST,
    FEAT_MIN_ANGULAR_SEP,
    FEAT_MIN_DIST,
    GLOBAL_STATE_DIM,
    BasePolicy,
    CoverageHeuristicPolicy,
    FarthestViewPolicy,
    RandomPolicy,
    SB3MaskablePolicy,
    ViewfinderEnv,
    compute_candidate_features,
    make_policy,
)

TRUCK_SCENE = Path(__file__).resolve().parent.parent / "datasets" / "tandt" / "truck"


@pytest.fixture(scope="module")
def truck_scene() -> SceneBundle:
    if TRUCK_SCENE.exists():
        try:
            return SceneBundle.load(TRUCK_SCENE, downsample=4, holdout_stride=8, load_images=False)
        except ImportError:
            pass
    return make_synthetic_scene(name="synthetic_truck", n_cameras=48, holdout_stride=8, seed=0)


def _run_episode(env: ViewfinderEnv, policy: BasePolicy, seed: int) -> dict[str, object]:
    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)
    chosen_actions: list[int] = []
    chosen_cams: list[int] = []
    total_reward = 0.0
    done = False
    while not done:
        mask = env.action_masks()
        action = policy.select_action(obs, mask)
        assert mask[action], f"Policy {policy.name} chose masked action {action}"
        obs, reward, terminated, truncated, info = env.step(action)
        chosen_actions.append(action)
        chosen_cams.append(int(info["chosen_cam_idx"]))
        total_reward += float(reward)
        done = bool(terminated or truncated)
    return {
        "final_psnr": float(info["psnr"]),
        "final_ssim": float(info["ssim"]),
        "total_reward": total_reward,
        "chosen_actions": chosen_actions,
        "chosen_cams": chosen_cams,
        "active_views": info["active_views"],
        "travel_norm": float(info["cumulative_travel_norm"]),
    }


def test_gymnasium_spaces_and_action_masks(truck_scene: SceneBundle) -> None:
    budget = 8
    env = ViewfinderEnv(scene=truck_scene, backend="mock", budget=budget, initial_views=1)
    try:
        n = truck_scene.n_candidates
        assert env.action_space.n == n

        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert obs["candidate_features"].shape == (n, CANDIDATE_FEATURE_DIM)
        assert obs["global_state"].shape == (GLOBAL_STATE_DIM,)
        assert obs["action_mask"].shape == (n,)
        assert obs["action_mask"].dtype == np.int8

        mask = env.action_masks()
        assert mask.dtype == np.bool_
        assert mask.shape == (n,)
        assert int(mask.sum()) == n - 1
        np.testing.assert_array_equal(obs["action_mask"], mask.astype(np.int8))

        # Initial captured view must have captured flag = 1.0 and min_dist = 0.0
        init_action = int(info["chosen_action"])
        assert not mask[init_action]
        assert obs["candidate_features"][init_action, FEAT_CAPTURED] == pytest.approx(1.0)
        assert obs["candidate_features"][init_action, FEAT_MIN_DIST] == pytest.approx(0.0, abs=1e-5)
        assert obs["candidate_features"][init_action, FEAT_MIN_ANGULAR_SEP] == pytest.approx(
            0.0, abs=1e-5
        )
        assert obs["candidate_features"][init_action, FEAT_DIST_FROM_LAST] == pytest.approx(
            0.0, abs=1e-5
        )

        # Step through the entire episode verifying mask shrinks by 1 each step
        seen = {init_action}
        eval_set = set(truck_scene.eval_indices)
        for step_idx in range(1, budget + 1):
            valid = np.flatnonzero(env.action_masks())
            act = int(valid[0])
            obs, reward, terminated, truncated, step_info = env.step(act)
            assert env.observation_space.contains(obs)
            assert isinstance(reward, float)
            assert not truncated
            assert terminated == (step_idx == budget)
            assert act not in seen
            seen.add(act)
            assert int(step_info["chosen_cam_idx"]) not in eval_set
            assert set(step_info["active_views"]).isdisjoint(eval_set)

            new_mask = env.action_masks()
            assert not new_mask[act]
            assert int(new_mask.sum()) == n - 1 - step_idx
            np.testing.assert_array_equal(obs["action_mask"], new_mask.astype(np.int8))
            for key in (
                "psnr",
                "ssim",
                "delta_psnr",
                "chosen_cam_idx",
                "travel_dist",
                "n_gaussians",
                "step_time_s",
            ):
                assert key in step_info
    finally:
        env.close()


def test_duplicate_and_out_of_bounds_actions_rejected(truck_scene: SceneBundle) -> None:
    env = ViewfinderEnv(scene=truck_scene, backend="mock", budget=5)
    try:
        _, info = env.reset(seed=7)
        init_action = int(info["chosen_action"])
        with pytest.raises(ValueError, match="already been captured"):
            env.step(init_action)

        valid = int(np.flatnonzero(env.action_masks())[0])
        env.step(valid)
        with pytest.raises(ValueError, match="already been captured"):
            env.step(valid)

        with pytest.raises(ValueError, match="out of bounds"):
            env.step(-1)
        with pytest.raises(ValueError, match="out of bounds"):
            env.step(env.n_candidates)
    finally:
        env.close()


def test_determinism_and_travel_cost_reward(truck_scene: SceneBundle) -> None:
    env1 = ViewfinderEnv(
        scene=truck_scene, backend="mock", budget=6, travel_cost_weight=0.25
    )
    env2 = ViewfinderEnv(
        scene=truck_scene, backend="mock", budget=6, travel_cost_weight=0.25
    )
    try:
        obs1, info1 = env1.reset(seed=123)
        obs2, info2 = env2.reset(seed=123)
        assert info1["chosen_cam_idx"] == info2["chosen_cam_idx"]
        for k in obs1:
            np.testing.assert_allclose(obs1[k], obs2[k], atol=1e-6)

        pol1 = CoverageHeuristicPolicy()
        pol2 = CoverageHeuristicPolicy()
        for _ in range(6):
            a1 = pol1.select_action(obs1, env1.action_masks())
            a2 = pol2.select_action(obs2, env2.action_masks())
            assert a1 == a2
            obs1, r1, t1, _, i1 = env1.step(a1)
            obs2, r2, t2, _, _i2 = env2.step(a2)
            assert t1 == t2
            assert r1 == pytest.approx(r2, abs=1e-6)
            expected_r = i1["delta_psnr"] - 0.25 * i1["travel_dist_norm"]
            assert r1 == pytest.approx(expected_r, abs=1e-6)
            for k in obs1:
                np.testing.assert_allclose(obs1[k], obs2[k], atol=1e-6)
    finally:
        env1.close()
        env2.close()


def test_baselines_protocol_and_performance_on_mock(truck_scene: SceneBundle) -> None:
    env = ViewfinderEnv(scene=truck_scene, backend="mock", budget=15)
    try:
        random_pol = RandomPolicy(seed=0)
        farthest_pol = FarthestViewPolicy()
        coverage_pol = CoverageHeuristicPolicy()

        for pol in (random_pol, farthest_pol, coverage_pol):
            assert isinstance(pol, BasePolicy)

        seeds = [0, 1, 2, 3, 4]
        rand_psnrs = [float(_run_episode(env, random_pol, s)["final_psnr"]) for s in seeds]
        far_psnrs = [float(_run_episode(env, farthest_pol, s)["final_psnr"]) for s in seeds]
        cov_psnrs = [float(_run_episode(env, coverage_pol, s)["final_psnr"]) for s in seeds]

        mean_rand = float(np.mean(rand_psnrs))
        mean_far = float(np.mean(far_psnrs))
        mean_cov = float(np.mean(cov_psnrs))

        # Geometric heuristics should outperform random view selection on MockGSTrainer
        assert mean_far > mean_rand, f"Expected farthest ({mean_far:.2f}) > random ({mean_rand:.2f})"
        assert mean_cov > mean_rand, f"Expected coverage ({mean_cov:.2f}) > random ({mean_rand:.2f})"

        # RandomPolicy determinism across reset()
        res_a = _run_episode(env, RandomPolicy(seed=99), seed=5)
        res_b = _run_episode(env, RandomPolicy(seed=99), seed=5)
        assert res_a["chosen_actions"] == res_b["chosen_actions"]
    finally:
        env.close()


def test_injected_trainer_is_not_closed_by_env(truck_scene: SceneBundle) -> None:
    class _SpyTrainer(MockGSTrainer):
        def __init__(self, scene: SceneBundle) -> None:
            super().__init__(scene)
            self.closed = False

        def close(self) -> None:
            self.closed = True
            super().close()

    spy = _SpyTrainer(truck_scene)
    env = ViewfinderEnv(scene=truck_scene, trainer=spy, budget=3)
    env.reset(seed=0)
    env.close()
    assert not spy.closed, "ViewfinderEnv must not close an externally injected trainer."
    spy.close()
    assert spy.closed


def test_feature_builder_indexed_matches_pose_mode(truck_scene: SceneBundle) -> None:
    """Verify LiveAdapter pose-based feature computation matches ViewfinderEnv indexed mode."""
    env = ViewfinderEnv(scene=truck_scene, backend="mock", budget=4)
    try:
        obs, _ = env.reset(seed=11)
        for _ in range(3):
            act = FarthestViewPolicy().select_action(obs, env.action_masks())
            obs, _, _, _, _ = env.step(act)

        cap_mask = ~env.action_masks()
        pos = np.asarray(truck_scene.candidate_normalized_positions, dtype=np.float32)
        dirs = np.asarray(truck_scene.candidate_look_dirs, dtype=np.float32)
        last_pos = pos[env._last_cand_idx]

        pose_feats = compute_candidate_features(
            pos,
            dirs,
            cap_mask,
            captured_positions_norm=pos[cap_mask],
            captured_look_dirs=dirs[cap_mask],
            last_position_norm=last_pos,
        )
        np.testing.assert_allclose(pose_feats, obs["candidate_features"], atol=1e-5)
    finally:
        env.close()


def test_maskable_ppo_smoke_train_and_sb3_policy_roundtrip(
    truck_scene: SceneBundle, tmp_path: Path
) -> None:
    raw_env = ViewfinderEnv(scene=truck_scene, backend="mock", budget=6)
    masked_env = ActionMasker(raw_env, lambda e: e.action_masks())
    try:
        model = MaskablePPO(
            "MultiInputPolicy",
            masked_env,
            n_steps=12,
            batch_size=6,
            n_epochs=2,
            seed=0,
            verbose=0,
        )
        model.learn(total_timesteps=24)

        ckpt_path = tmp_path / "maskable_ppo_smoke.zip"
        model.save(str(ckpt_path))
        assert ckpt_path.exists()

        # Reload via SB3MaskablePolicy and via make_policy("ppo:...")
        loaded_policy = SB3MaskablePolicy(ckpt_path)
        assert isinstance(loaded_policy, BasePolicy)
        res = _run_episode(raw_env, loaded_policy, seed=0)
        assert len(res["chosen_actions"]) == 6  # type: ignore[arg-type]
        assert len(set(res["chosen_actions"])) == 6  # type: ignore[arg-type]
        assert res["final_psnr"] > 0.0  # type: ignore[operator]

        via_factory = make_policy(f"ppo:{ckpt_path}")
        assert isinstance(via_factory, SB3MaskablePolicy)
        res2 = _run_episode(raw_env, via_factory, seed=0)
        assert res2["chosen_actions"] == res["chosen_actions"]
    finally:
        raw_env.close()


def test_render_rgb_array_mode(truck_scene: SceneBundle) -> None:
    env = ViewfinderEnv(
        scene=truck_scene, backend="mock", budget=2, render_mode="rgb_array"
    )
    try:
        env.reset(seed=0)
        frame = env.render()
        assert frame is not None
        assert frame.dtype == np.uint8
        assert frame.ndim == 3 and frame.shape[2] == 3
    finally:
        env.close()
