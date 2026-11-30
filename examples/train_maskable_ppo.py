"""Train a MaskablePPO Next-Best-View policy on ViewfinderEnv and compare against baselines.

Example usage:
    .venv/bin/python examples/train_maskable_ppo.py \
        --scene datasets/tandt/truck \
        --backend mock \
        --budget 15 \
        --total-timesteps 4096 \
        --save-path outputs/train/maskable_ppo.zip \
        --eval-episodes 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from viewfinder_gs.core import IncrementalGSTrainer, MockGSTrainer, SceneBundle
from viewfinder_gs.env import (
    BasePolicy,
    CoverageHeuristicPolicy,
    FarthestViewPolicy,
    RandomPolicy,
    SB3MaskablePolicy,
    ViewfinderEnv,
)


def _mask_fn(env: ViewfinderEnv) -> np.ndarray:
    return env.action_masks()


def evaluate_policy(
    env: ViewfinderEnv,
    policy: BasePolicy,
    seeds: list[int],
) -> dict[str, float]:
    """Run a policy across fixed episode seeds and summarize metrics."""
    final_psnrs: list[float] = []
    final_ssims: list[float] = []
    total_rewards: list[float] = []
    total_travels: list[float] = []

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        policy.reset(seed=seed)
        ep_reward = 0.0
        done = False
        info: dict[str, float] = {}
        while not done:
            mask = env.action_masks()
            action = policy.select_action(obs, mask)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = bool(terminated or truncated)

        final_psnrs.append(float(info["psnr"]))
        final_ssims.append(float(info["ssim"]))
        total_rewards.append(ep_reward)
        total_travels.append(float(info["cumulative_travel_norm"]))

    return {
        "mean_psnr": float(np.mean(final_psnrs)),
        "std_psnr": float(np.std(final_psnrs)),
        "mean_ssim": float(np.mean(final_ssims)),
        "mean_reward": float(np.mean(total_rewards)),
        "mean_travel": float(np.mean(total_travels)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO on ViewfinderEnv and benchmark against heuristic baselines."
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="datasets/tandt/truck",
        help="Path to COLMAP scene directory (default: datasets/tandt/truck).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["mock", "perf-gs"],
        default="mock",
        help="Trainer backend (default: mock).",
    )
    parser.add_argument("--budget", type=int, default=15, help="Views to capture per episode.")
    parser.add_argument(
        "--steps-per-view",
        type=int,
        default=40,
        help="GS optimization steps per added view.",
    )
    parser.add_argument(
        "--travel-cost-weight",
        type=float,
        default=0.0,
        help="Optional travel penalty weight in reward.",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=4,
        help="Image downsample factor when loading SceneBundle.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=4096,
        help="Total MaskablePPO training timesteps.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=128,
        help="Rollout buffer length per PPO update.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Minibatch size per PPO gradient step.",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument(
        "--save-path",
        type=str,
        default="outputs/train/maskable_ppo.zip",
        help="Path to save trained MaskablePPO checkpoint.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of fixed-seed evaluation episodes per policy.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    t0 = time.perf_counter()
    scene = SceneBundle.load(
        args.scene,
        downsample=args.downsample,
        load_images=(args.backend == "perf-gs"),
    )
    if args.backend == "perf-gs":
        trainer = IncrementalGSTrainer(scene)
    else:
        trainer = MockGSTrainer(scene)

    try:
        raw_env = ViewfinderEnv(
            scene=scene,
            trainer=trainer,
            backend=args.backend,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            travel_cost_weight=args.travel_cost_weight,
        )
        masked_env = ActionMasker(raw_env, _mask_fn)

        n_steps = max(args.budget, min(args.n_steps, args.total_timesteps))
        batch_size = min(args.batch_size, n_steps)

        print(
            f"[viewfinder-gs] Scene={scene.name} ({scene.n_candidates} candidates, "
            f"{scene.n_eval} eval) | backend={args.backend} | budget={args.budget}"
        )
        print(
            f"[viewfinder-gs] Training MaskablePPO for {args.total_timesteps} timesteps "
            f"(n_steps={n_steps}, batch_size={batch_size}, lr={args.lr})..."
        )

        model = MaskablePPO(
            "MultiInputPolicy",
            masked_env,
            learning_rate=args.lr,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=0.99,
            seed=args.seed,
            verbose=0,
        )
        model.learn(total_timesteps=args.total_timesteps)

        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        train_s = time.perf_counter() - t0
        print(f"[viewfinder-gs] Saved checkpoint to {save_path} ({train_s:.2f}s elapsed)")

        # Evaluate trained policy (reloaded via SB3MaskablePolicy) vs heuristic baselines
        eval_seeds = [args.seed + i for i in range(args.eval_episodes)]
        policies: list[tuple[str, BasePolicy]] = [
            ("random", RandomPolicy(seed=args.seed)),
            ("farthest", FarthestViewPolicy()),
            ("coverage", CoverageHeuristicPolicy()),
            ("maskable_ppo", SB3MaskablePolicy(save_path, name="maskable_ppo")),
        ]

        print(f"\nEvaluation ({args.eval_episodes} episodes, seeds={eval_seeds}):")
        print(
            f"{'Policy':<16} | {'Final PSNR (dB)':>18} | {'Final SSIM':>10} | "
            f"{'Total Reward':>12} | {'Travel Norm':>11}"
        )
        print("-" * 79)
        for label, policy in policies:
            stats = evaluate_policy(raw_env, policy, eval_seeds)
            print(
                f"{label:<16} | "
                f"{stats['mean_psnr']:8.2f} +/- {stats['std_psnr']:5.2f} | "
                f"{stats['mean_ssim']:10.4f} | "
                f"{stats['mean_reward']:12.3f} | "
                f"{stats['mean_travel']:11.3f}"
            )
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
