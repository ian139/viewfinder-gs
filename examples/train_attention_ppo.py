"""Two-stage Set-Transformer Attention Pointer PPO training for Active View Planning.

Stage 1: Fast pretraining on `MockGSTrainer` (or direct `perf-gs`).
Stage 2: Optional real-GPU `perf-gs` fine-tuning (`--finetune-perfgs-episodes N`)
         directly on Vulkan/MoltenVK 3DGS held-out PSNR rewards.

Example usage:
    .venv/bin/python examples/train_attention_ppo.py \
        --scene datasets/tandt/truck \
        --budget 15 \
        --travel-cost 0.0 \
        --include-recon-features \
        --total-timesteps 4800 \
        --finetune-perfgs-episodes 4 \
        --save-path outputs/train/attention_ppo.pt
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from viewfinder_gs.core import IncrementalGSTrainer, MockGSTrainer, SceneBundle
from viewfinder_gs.env import (
    AttentionPointerPolicy,
    AttentionPPOTrainer,
    BasePolicy,
    CoverageHeuristicPolicy,
    FarthestViewPolicy,
    PPOConfig,
    RandomPolicy,
    UncertaintyHeuristicPolicy,
    ViewfinderEnv,
    make_policy,
)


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
        description="Train permutation-equivariant AttentionPointerNet PPO on ViewfinderEnv."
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
        help="Stage-1 trainer backend (default: mock).",
    )
    parser.add_argument("--budget", type=int, default=15, help="Views to capture per episode.")
    parser.add_argument(
        "--steps-per-view",
        type=int,
        default=30,
        help="GS optimization steps per added view.",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=None,
        help="Initial GS optimization steps on reset (defaults to --steps-per-view).",
    )
    parser.add_argument(
        "--init-mode",
        type=str,
        choices=["colmap", "random_cloud"],
        default="colmap",
        help="3DGS initialization mode for perf-gs (default: colmap).",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=0,
        help="Spherical harmonics degree for perf-gs (default: 0).",
    )
    parser.add_argument(
        "--eval-subsample",
        type=int,
        default=None,
        help="Optional eval view subsample count for faster perf-gs steps.",
    )
    parser.add_argument(
        "--bc-episodes",
        type=int,
        default=0,
        help="Optional Stage-0 behavior-cloning warm-start episodes (default: 0).",
    )
    parser.add_argument(
        "--bc-expert",
        type=str,
        default="uncertainty",
        help="Expert policy spec for behavior cloning warm-start (default: uncertainty).",
    )
    parser.add_argument(
        "--bc-epochs",
        type=int,
        default=15,
        help="Behavior cloning epochs (default: 15).",
    )
    parser.add_argument(
        "--bc-lr",
        type=float,
        default=1e-3,
        help="Behavior cloning learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--bc-backend",
        type=str,
        choices=["mock", "perf-gs"],
        default="mock",
        help="Backend used to roll out expert trajectories for BC (default: mock).",
    )
    parser.add_argument(
        "--travel-cost",
        "--travel-cost-weight",
        dest="travel_cost",
        type=float,
        default=0.0,
        help="Travel distance penalty weight lambda in reward.",
    )
    parser.add_argument(
        "--include-recon-features",
        action="store_true",
        help="Include zero-leakage 3DGS visibility reconstruction features (14-dim).",
    )
    parser.add_argument("--downsample", type=int, default=4, help="Image downsample factor.")
    parser.add_argument("--max-splats", type=int, default=200_000, help="Max 3DGS primitives.")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=14400,
        help="Stage-1 PPO training timesteps.",
    )
    parser.add_argument("--n-steps", type=int, default=240, help="Rollout horizon per PPO update.")
    parser.add_argument("--batch-size", type=int, default=60, help="Minibatch size per PPO epoch.")
    parser.add_argument("--n-epochs", type=int, default=6, help="PPO epochs per update.")
    parser.add_argument("--lr", type=float, default=2e-3, help="Stage-1 learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Entropy bonus coefficient.")
    parser.add_argument("--d-model", type=int, default=64, help="Set-Transformer hidden dimension.")
    parser.add_argument("--n-heads", type=int, default=4, help="Attention heads.")
    parser.add_argument("--n-layers", type=int, default=2, help="Self-attention layers.")
    parser.add_argument(
        "--finetune-perfgs-episodes",
        type=int,
        default=0,
        help="Optional Stage-2 real-GPU perf-gs fine-tuning episodes.",
    )
    parser.add_argument(
        "--finetune-steps-per-view",
        type=int,
        default=30,
        help="GS iterations per view during Stage-2 perf-gs fine-tuning.",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-4,
        help="Learning rate for Stage-2 perf-gs fine-tuning.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="outputs/train/attention_ppo.pt",
        help="Output .pt checkpoint path.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Fixed-seed evaluation episodes per policy after training (0 to skip).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    need_images = (
        args.backend == "perf-gs"
        or args.finetune_perfgs_episodes > 0
        or (args.bc_episodes > 0 and args.bc_backend == "perf-gs")
    )
    scene = SceneBundle.load(
        args.scene,
        downsample=args.downsample,
        load_images=need_images,
    )

    if args.backend == "perf-gs":
        stage1_trainer = IncrementalGSTrainer(
            scene,
            max_splats=args.max_splats,
            init_mode=args.init_mode,
            sh_degree=args.sh_degree,
            eval_subsample=args.eval_subsample,
        )
    else:
        stage1_trainer = MockGSTrainer(scene, max_splats=args.max_splats)

    gpu_trainer: IncrementalGSTrainer | None = None
    try:
        stage1_env = ViewfinderEnv(
            scene=scene,
            trainer=stage1_trainer,
            backend=args.backend,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            init_steps=args.init_steps,
            travel_cost_weight=args.travel_cost,
            include_recon_features=args.include_recon_features,
        )

        config = PPOConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            lr=args.lr,
            ent_coef=args.ent_coef,
            n_steps=max(args.budget, min(args.n_steps, max(args.total_timesteps, args.budget))),
            batch_size=min(args.batch_size, max(args.budget, args.n_steps)),
            n_epochs=args.n_epochs,
            seed=args.seed,
        )
        ppo = AttentionPPOTrainer(
            feat_dim=stage1_env.candidate_feature_dim,
            config=config,
        )

        print(
            f"[AttentionPPO] Scene={scene.name} (N={scene.n_candidates}, eval={scene.n_eval}) | "
            f"backend={args.backend} | init_mode={args.init_mode} | sh={args.sh_degree} | "
            f"budget={args.budget} | travel_cost={args.travel_cost} | "
            f"recon_features={args.include_recon_features} (F={stage1_env.candidate_feature_dim})"
        )

        # Stage 0: Optional Behavior Cloning warm-start
        if args.bc_episodes > 0:
            t_bc = time.perf_counter()
            expert = make_policy(args.bc_expert, seed=args.seed)
            if args.bc_backend == "perf-gs":
                if args.backend == "perf-gs":
                    bc_trainer = stage1_trainer
                else:
                    gpu_trainer = IncrementalGSTrainer(
                        scene,
                        max_splats=args.max_splats,
                        init_mode=args.init_mode,
                        sh_degree=args.sh_degree,
                        eval_subsample=args.eval_subsample,
                    )
                    bc_trainer = gpu_trainer
                bc_env = ViewfinderEnv(
                    scene=scene,
                    trainer=bc_trainer,
                    backend="perf-gs",
                    budget=args.budget,
                    steps_per_view=args.finetune_steps_per_view,
                    init_steps=args.init_steps,
                    travel_cost_weight=args.travel_cost,
                    include_recon_features=args.include_recon_features,
                )
            else:
                bc_env = stage1_env

            bc_stats = ppo.behavior_clone(
                bc_env,
                expert,
                n_episodes=args.bc_episodes,
                n_epochs=args.bc_epochs,
                lr=args.bc_lr,
            )
            print(
                f"[AttentionPPO] Stage-0 BC ({args.bc_expert}, {args.bc_episodes} eps on "
                f"{args.bc_backend}) finished in {time.perf_counter() - t_bc:.2f}s | "
                f"loss={bc_stats['bc_loss']:.3f} | acc={bc_stats['bc_acc']:.3f} | "
                f"expert_psnr={bc_stats['mean_ep_psnr']:.2f} dB"
            )

        if args.total_timesteps > 0:
            ppo.train(stage1_env, total_timesteps=args.total_timesteps, log_interval=5)
            stage1_s = time.perf_counter() - t0
            print(f"[AttentionPPO] Stage-1 finished in {stage1_s:.2f}s.")

        # Stage 2: Optional real-GPU perf-gs fine-tuning
        if args.finetune_perfgs_episodes > 0:
            t_ft = time.perf_counter()
            if args.backend == "perf-gs":
                ft_trainer = stage1_trainer
            elif gpu_trainer is not None:
                ft_trainer = gpu_trainer
            else:
                gpu_trainer = IncrementalGSTrainer(
                    scene,
                    max_splats=args.max_splats,
                    init_mode=args.init_mode,
                    sh_degree=args.sh_degree,
                    eval_subsample=args.eval_subsample,
                )
                ft_trainer = gpu_trainer
            ft_env = ViewfinderEnv(
                scene=scene,
                trainer=ft_trainer,
                backend="perf-gs",
                budget=args.budget,
                steps_per_view=args.finetune_steps_per_view,
                init_steps=args.init_steps,
                travel_cost_weight=args.travel_cost,
                include_recon_features=args.include_recon_features,
            )
            print(
                f"[AttentionPPO] Stage-2 fine-tuning on real perf-gs ({args.init_mode}) for "
                f"{args.finetune_perfgs_episodes} episodes (lr={args.finetune_lr})..."
            )
            ft_hist = ppo.finetune(
                ft_env,
                n_episodes=args.finetune_perfgs_episodes,
                lr=args.finetune_lr,
                update_every_episodes=min(2, args.finetune_perfgs_episodes),
            )
            if ft_hist:
                last_ft = ft_hist[-1]
                print(
                    f"[AttentionPPO] Stage-2 finished in {time.perf_counter() - t_ft:.2f}s | "
                    f"last chunk ep_psnr={last_ft['mean_ep_psnr']:.2f} dB | "
                    f"ep_rew={last_ft['mean_ep_reward']:.2f}"
                )

        save_path = ppo.save(
            args.save_path,
            metadata={
                "scene": scene.name,
                "n_candidates_train": scene.n_candidates,
                "budget": args.budget,
                "travel_cost": args.travel_cost,
                "include_recon_features": args.include_recon_features,
                "init_mode": args.init_mode,
                "sh_degree": args.sh_degree,
                "bc_episodes": args.bc_episodes,
                "bc_expert": args.bc_expert if args.bc_episodes > 0 else None,
                "total_timesteps": args.total_timesteps,
                "finetune_perfgs_episodes": args.finetune_perfgs_episodes,
                "seed": args.seed,
            },
        )
        print(f"[AttentionPPO] Saved checkpoint to {save_path} ({time.perf_counter() - t0:.2f}s total)")

        if args.eval_episodes > 0:
            eval_seeds = [args.seed + i for i in range(args.eval_episodes)]
            policies: list[tuple[str, BasePolicy]] = [
                ("random", RandomPolicy(seed=args.seed)),
                ("farthest", FarthestViewPolicy()),
                ("coverage", CoverageHeuristicPolicy()),
                ("uncertainty", UncertaintyHeuristicPolicy()),
                ("attention_ppo", AttentionPointerPolicy(save_path, name="attention_ppo")),
            ]
            print(f"\nStage-1 Backend Evaluation ({args.eval_episodes} episodes, seeds={eval_seeds}):")
            print(
                f"{'Policy':<16} | {'Final PSNR (dB)':>18} | {'Final SSIM':>10} | "
                f"{'Total Reward':>12} | {'Travel Norm':>11}"
            )
            print("-" * 79)
            for label, policy in policies:
                stats = evaluate_policy(stage1_env, policy, eval_seeds)
                print(
                    f"{label:<16} | "
                    f"{stats['mean_psnr']:8.2f} +/- {stats['std_psnr']:5.2f} | "
                    f"{stats['mean_ssim']:10.4f} | "
                    f"{stats['mean_reward']:12.3f} | "
                    f"{stats['mean_travel']:11.3f}"
                )
    finally:
        if gpu_trainer is not None:
            gpu_trainer.close()
        stage1_trainer.close()


if __name__ == "__main__":
    main()
