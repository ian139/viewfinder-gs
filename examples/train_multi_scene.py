"""Multi-scene Active View Planning PPO trainer for `VisualPointerNet` and `AttentionPointerNet`.

Trains a single permutation-equivariant policy across multiple heterogeneous 3DGS
scenes (with different candidate counts `N`) via:
  - Stage 0 (optional): Multi-scene Behavior Cloning warm-start (`--bc-episodes`)
  - Stage 1 (optional): Fast multi-scene Mock PPO pretraining (`--total-timesteps`)
  - Stage 2 (optional): Real-GPU `perf-gs` multi-scene PPO fine-tuning (`--finetune-perfgs-episodes`)

Shares one Vulkan `spy.Device` and `SlangSessions` across scenes so shaders compile
only once while keeping GPU memory bounded via `stream_targets=True` and clean teardown.

Example usage:
    .venv/bin/python examples/train_multi_scene.py \
        --scenes datasets/tandt/truck datasets/db/playroom datasets/db/drjohnson \
        --arch visual \
        --init-mode random_cloud \
        --sh-degree 1 \
        --budget 15 \
        --steps-per-view 80 \
        --travel-cost 0.0 \
        --bc-episodes 9 \
        --bc-expert uncertainty \
        --finetune-perfgs-episodes 9 \
        --save-path outputs/models/visual_ppo_multiscene.pt
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from viewfinder_gs.core import IncrementalGSTrainer, MockGSTrainer, SceneBundle
from viewfinder_gs.env import (
    AttentionPPOTrainer,
    PPOConfig,
    ViewfinderEnv,
    VisualPPOConfig,
    VisualPPOTrainer,
    make_policy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-scene training CLI for VisualPointerNet and AttentionPointerNet."
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        required=True,
        help="One or more COLMAP scene directories to train across.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["attention", "visual"],
        default="visual",
        help="Policy architecture to train (default: visual).",
    )
    parser.add_argument(
        "--init-mode",
        type=str,
        choices=["random_cloud", "colmap"],
        default="random_cloud",
        help="3DGS initialization mode for perf-gs (default: random_cloud).",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=1,
        help="Spherical harmonics degree for perf-gs (default: 1).",
    )
    parser.add_argument("--budget", type=int, default=15, help="Views to capture per episode.")
    parser.add_argument(
        "--steps-per-view",
        type=int,
        default=80,
        help="GS optimization steps per added view.",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=None,
        help="Initial GS optimization steps on reset (defaults to --steps-per-view).",
    )
    parser.add_argument(
        "--travel-cost",
        "--travel-cost-weight",
        dest="travel_cost",
        type=float,
        default=0.0,
        help="Travel distance penalty weight lambda in reward (default: 0.0).",
    )
    parser.add_argument(
        "--include-recon-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include zero-leakage 3DGS visibility reconstruction features (default: True).",
    )
    parser.add_argument(
        "--visual-probe-k",
        type=int,
        default=12,
        help="Number of candidate renders probed per step for --arch visual (default: 12).",
    )
    parser.add_argument(
        "--visual-probe-height",
        type=int,
        default=36,
        help="Downsampled probe render height (default: 36).",
    )
    parser.add_argument(
        "--visual-probe-width",
        type=int,
        default=64,
        help="Downsampled probe render width (default: 64).",
    )
    parser.add_argument("--downsample", type=int, default=4, help="Scene image downsample factor.")
    parser.add_argument("--max-splats", type=int, default=200_000, help="Max 3DGS primitives.")
    parser.add_argument(
        "--eval-subsample",
        type=int,
        default=None,
        help="Optional eval view subsample count during perf-gs training.",
    )
    parser.add_argument(
        "--bc-episodes",
        type=int,
        default=9,
        help="Stage-0 behavior-cloning warm-start episodes across all scenes (default: 9).",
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
        help="Backend used to collect BC demonstrations (default: mock).",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=0,
        help="Optional Stage-1 mock PPO pretraining timesteps across all scenes (default: 0).",
    )
    parser.add_argument(
        "--finetune-perfgs-episodes",
        type=int,
        default=6,
        help="Stage-2 real-GPU perf-gs PPO fine-tuning episodes across all scenes (default: 6).",
    )
    parser.add_argument(
        "--finetune-steps-per-view",
        type=int,
        default=None,
        help="GS iterations per view during Stage-2 perf-gs fine-tuning (defaults to --steps-per-view).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1.5e-4,
        help="Learning rate for Stage-2 perf-gs fine-tuning (default: 1.5e-4).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=4,
        help="PPO epochs per Stage-2 update chunk (default: 4).",
    )
    parser.add_argument(
        "--update-every-episodes",
        type=int,
        default=None,
        help="Episodes per Stage-2 PPO update (defaults to len(--scenes)).",
    )
    parser.add_argument("--n-steps", type=int, default=180, help="Rollout horizon per Stage-1 update.")
    parser.add_argument("--batch-size", type=int, default=32, help="PPO minibatch size.")
    parser.add_argument("--n-epochs", type=int, default=4, help="PPO epochs per Stage-1 update.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Stage-1 PPO learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.002, help="Entropy bonus coefficient.")
    parser.add_argument("--d-vis", type=int, default=32, help="Visual CNN embedding dimension.")
    parser.add_argument("--d-model", type=int, default=64, help="Set-Transformer hidden dimension.")
    parser.add_argument("--n-heads", type=int, default=4, help="Attention heads.")
    parser.add_argument("--n-layers", type=int, default=2, help="Self-attention layers.")
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Output .pt checkpoint path.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default=None,
        help="Warm-start model weights from an existing .pt checkpoint (same arch/dims).",
    )
    parser.add_argument(
        "--final-recon-iters",
        type=int,
        default=0,
        help="If > 0, add an end-of-episode reward from a final reconstruction of the "
        "captured photos with this many iterations (perf-gs fine-tuning only).",
    )
    parser.add_argument("--final-reward-weight", type=float, default=1.0,
                        help="Weight on the final-reconstruction score (psnr + 0.5 * worst view).")
    parser.add_argument("--preview-reward-weight", type=float, default=1.0,
                        help="Weight on the per-photo preview PSNR gain (shaping).")
    parser.add_argument(
        "--budget-choices",
        type=int,
        nargs="+",
        default=None,
        help="Sample the episode photo budget from these values on every reset "
        "(e.g. 15 30). Overrides --budget for training episodes.",
    )
    return parser.parse_args()


def _randomize_budget(env: Any, choices: list[int], seed: int) -> None:
    """Make ``env.reset`` draw a fresh photo budget from ``choices`` each episode."""
    rng = np.random.default_rng(seed)
    orig_reset = env.reset

    def reset(*a: Any, **k: Any) -> Any:
        env.budget = int(rng.choice(choices))
        return orig_reset(*a, **k)

    env.reset = reset


def _create_shared_gpu_context() -> tuple[Any, Any]:
    """Create one shared Vulkan device and SlangSessions reused across all scenes."""
    from trainer.backend.compute.device import create_device
    from trainer.config.config import ShaderSpecialization
    from trainer.frontend.factory import SlangSessions, shader_defines

    spec = ShaderSpecialization(hardness_is_one=True)
    device = create_device(backend="vulkan", defines=shader_defines(spec))
    sessions = SlangSessions(device)
    return device, sessions


def _build_env(
    scene: SceneBundle,
    trainer: Any,
    *,
    backend: str,
    args: argparse.Namespace,
    steps_per_view: int,
) -> ViewfinderEnv:
    use_visual = args.arch == "visual"
    return ViewfinderEnv(
        scene=scene,
        trainer=trainer,
        backend=backend,  # type: ignore[arg-type]
        budget=args.budget,
        steps_per_view=steps_per_view,
        init_steps=args.init_steps,
        travel_cost_weight=args.travel_cost,
        include_recon_features=args.include_recon_features,
        include_visual_probes=use_visual,
        visual_probe_k=args.visual_probe_k,
        visual_probe_size=(args.visual_probe_height, args.visual_probe_width),
        **_final_reward_kwargs(args, backend),
    )


def _final_reward_kwargs(args: argparse.Namespace, backend: str) -> dict[str, Any]:
    """Env kwargs for the end-of-episode final-reconstruction reward (perf-gs only)."""
    if backend != "perf-gs" or args.final_recon_iters <= 0:
        return {}
    from viewfinder_gs.core.recon import HD_RECIPE

    return {
        "final_recon": dict(HD_RECIPE, iters=int(args.final_recon_iters)),
        "final_reward_weight": args.final_reward_weight,
        "preview_reward_weight": args.preview_reward_weight,
    }


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    use_visual = args.arch == "visual"
    need_gpu = args.finetune_perfgs_episodes > 0 or (
        args.bc_episodes > 0 and args.bc_backend == "perf-gs"
    )
    # Mock visual probes also benefit from loaded RGB if available, but load_images=need_gpu
    # keeps mock-only runs ultra-fast (MockGSTrainer synthesizes deterministic coverage gradients).
    load_images = bool(need_gpu)

    scenes: list[SceneBundle] = [
        SceneBundle.load(path, downsample=args.downsample, load_images=load_images)
        for path in args.scenes
    ]
    scene_summary = ", ".join(f"{s.name}(N={s.n_candidates})" for s in scenes)
    print(
        f"[MultiScene:{args.arch}] Scenes=[{scene_summary}] | init_mode={args.init_mode} | "
        f"sh={args.sh_degree} | budget={args.budget} | travel_cost={args.travel_cost} | "
        f"recon={args.include_recon_features} | visual_probes={use_visual}"
    )

    mock_trainers: list[MockGSTrainer] = []
    mock_envs: list[ViewfinderEnv] = []
    gpu_trainers: list[IncrementalGSTrainer] = []
    gpu_envs: list[ViewfinderEnv] = []
    shared_device: Any = None
    shared_sessions: Any = None

    try:
        need_mock = args.total_timesteps > 0 or (args.bc_episodes > 0 and args.bc_backend == "mock")
        if need_mock or not need_gpu:
            for scene in scenes:
                mt = MockGSTrainer(scene, max_splats=args.max_splats)
                mock_trainers.append(mt)
                mock_envs.append(
                    _build_env(
                        scene,
                        mt,
                        backend="mock",
                        args=args,
                        steps_per_view=args.steps_per_view,
                    )
                )

        ft_steps = (
            args.steps_per_view
            if args.finetune_steps_per_view is None
            else int(args.finetune_steps_per_view)
        )
        if need_gpu:
            shared_device, shared_sessions = _create_shared_gpu_context()
            for scene in scenes:
                gt = IncrementalGSTrainer(
                    scene,
                    max_splats=args.max_splats,
                    init_mode=args.init_mode,
                    sh_degree=args.sh_degree,
                    eval_subsample=args.eval_subsample,
                    stream_targets=True,
                    device=shared_device,
                    slang_sessions=shared_sessions,
                )
                gpu_trainers.append(gt)
                gpu_envs.append(
                    _build_env(
                        scene,
                        gt,
                        backend="perf-gs",
                        args=args,
                        steps_per_view=ft_steps,
                    )
                )

        if args.budget_choices:
            for i, env in enumerate([*gpu_envs, *mock_envs]):
                _randomize_budget(env, list(args.budget_choices), args.seed + 1000 + i)

        ref_env = gpu_envs[0] if gpu_envs else mock_envs[0]
        feat_dim = ref_env.candidate_feature_dim

        if use_visual:
            v_cfg = VisualPPOConfig(
                d_vis=args.d_vis,
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                lr=args.lr,
                ent_coef=args.ent_coef,
                n_steps=max(max(args.budget_choices or [args.budget]), args.n_steps),
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                seed=args.seed,
            )
            trainer: VisualPPOTrainer | AttentionPPOTrainer = VisualPPOTrainer(
                feat_dim=feat_dim,
                config=v_cfg,
            )
        else:
            a_cfg = PPOConfig(
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                lr=args.lr,
                ent_coef=args.ent_coef,
                n_steps=max(max(args.budget_choices or [args.budget]), args.n_steps),
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                seed=args.seed,
            )
            trainer = AttentionPPOTrainer(
                feat_dim=feat_dim,
                config=a_cfg,
            )

        if args.init_ckpt:
            import torch

            payload = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            trainer.model.load_state_dict(payload["model_state_dict"])
            print(f"[MultiScene:{args.arch}] Warm-started weights from {args.init_ckpt}")

        # Stage 0: Multi-scene Behavior Cloning warm-start
        if args.bc_episodes > 0:
            t_bc = time.perf_counter()
            bc_envs = gpu_envs if args.bc_backend == "perf-gs" else mock_envs
            expert = make_policy(args.bc_expert, seed=args.seed)
            if isinstance(trainer, VisualPPOTrainer):
                bc_stats = trainer.behavior_clone_multi_scene(
                    bc_envs,
                    expert,
                    n_episodes=args.bc_episodes,
                    n_epochs=args.bc_epochs,
                    batch_size=args.batch_size,
                    lr=args.bc_lr,
                )
                print(
                    f"[MultiScene:visual] Stage-0 BC ({args.bc_expert}, {args.bc_episodes} eps on "
                    f"{args.bc_backend}) done in {time.perf_counter() - t_bc:.2f}s | "
                    f"loss={bc_stats['bc_loss']:.3f} | acc={bc_stats['bc_acc']:.3f} | "
                    f"expert_psnr={bc_stats['mean_ep_psnr']:.2f} dB"
                )
            else:
                per_scene = max(1, args.bc_episodes // len(bc_envs))
                rem = max(0, args.bc_episodes - per_scene * len(bc_envs))
                for s_idx, env in enumerate(bc_envs):
                    n_ep_s = per_scene + (1 if s_idx < rem else 0)
                    bc_stats = trainer.behavior_clone(
                        env,
                        expert,
                        n_episodes=n_ep_s,
                        n_epochs=max(4, args.bc_epochs // len(bc_envs)),
                        batch_size=args.batch_size,
                        lr=args.bc_lr,
                        seed_offset=5000 + s_idx * 100,
                    )
                    print(
                        f"[MultiScene:attention] Stage-0 BC scene={env.scene.name} ({n_ep_s} eps) | "
                        f"loss={bc_stats['bc_loss']:.3f} | acc={bc_stats['bc_acc']:.3f} | "
                        f"expert_psnr={bc_stats['mean_ep_psnr']:.2f} dB"
                    )
                print(
                    f"[MultiScene:attention] Stage-0 BC finished in {time.perf_counter() - t_bc:.2f}s."
                )

        # Stage 1: Optional Mock PPO pretraining across all scenes
        if args.total_timesteps > 0:
            t_s1 = time.perf_counter()
            if isinstance(trainer, VisualPPOTrainer):
                trainer.train_multi_scene(
                    mock_envs,
                    total_timesteps=args.total_timesteps,
                    log_interval=5,
                )
            else:
                per_scene_steps = max(args.budget, args.total_timesteps // len(mock_envs))
                for env in mock_envs:
                    trainer.train(env, total_timesteps=per_scene_steps, log_interval=5)
            print(f"[MultiScene:{args.arch}] Stage-1 finished in {time.perf_counter() - t_s1:.2f}s.")

        # Stage 2: Real-GPU perf-gs multi-scene PPO fine-tuning
        if args.finetune_perfgs_episodes > 0:
            t_ft = time.perf_counter()
            chunk = (
                len(gpu_envs)
                if args.update_every_episodes is None
                else max(1, int(args.update_every_episodes))
            )
            print(
                f"[MultiScene:{args.arch}] Stage-2 perf-gs fine-tuning for "
                f"{args.finetune_perfgs_episodes} episodes across {len(gpu_envs)} scenes "
                f"(steps/view={ft_steps}, lr={args.finetune_lr})..."
            )
            if isinstance(trainer, VisualPPOTrainer):
                ft_hist = trainer.finetune_multi_scene(
                    gpu_envs,
                    n_episodes=args.finetune_perfgs_episodes,
                    lr=args.finetune_lr,
                    n_epochs=args.finetune_epochs,
                    batch_size=args.batch_size,
                    update_every_episodes=min(chunk, args.finetune_perfgs_episodes),
                )
                if ft_hist:
                    last = ft_hist[-1]
                    print(
                        f"[MultiScene:visual] Stage-2 done in {time.perf_counter() - t_ft:.2f}s | "
                        f"last chunk ep_psnr={last['mean_ep_psnr']:.2f} dB | "
                        f"ep_rew={last['mean_ep_reward']:.2f}"
                    )
            else:
                for ep in range(int(args.finetune_perfgs_episodes)):
                    env = gpu_envs[ep % len(gpu_envs)]
                    ft_hist = trainer.finetune(
                        env,
                        n_episodes=1,
                        lr=args.finetune_lr,
                        n_epochs=args.finetune_epochs,
                        batch_size=args.batch_size,
                        update_every_episodes=1,
                        seed_offset=1000 + ep * 17,
                    )
                    if ft_hist:
                        last = ft_hist[-1]
                        print(
                            f"[MultiScene:attention] Stage-2 ep {ep + 1}/{args.finetune_perfgs_episodes} "
                            f"({env.scene.name}) | psnr={last['mean_ep_psnr']:.2f} dB | "
                            f"rew={last['mean_ep_reward']:.2f}"
                        )
                print(
                    f"[MultiScene:attention] Stage-2 done in {time.perf_counter() - t_ft:.2f}s."
                )

        metadata = {
            "arch": "visual_pointer" if use_visual else "attention_pointer",
            "train_scenes": [s.name for s in scenes],
            "train_scene_paths": [str(p) for p in args.scenes],
            "n_candidates_train": [s.n_candidates for s in scenes],
            "budget": args.budget,
            "budget_choices": args.budget_choices,
            "init_ckpt": args.init_ckpt,
            "final_recon_iters": args.final_recon_iters,
            "final_reward_weight": args.final_reward_weight,
            "preview_reward_weight": args.preview_reward_weight,
            "steps_per_view": args.steps_per_view,
            "travel_cost": args.travel_cost,
            "include_recon_features": args.include_recon_features,
            "include_visual_probes": use_visual,
            "visual_probe_k": args.visual_probe_k if use_visual else 0,
            "visual_probe_size": (
                [args.visual_probe_height, args.visual_probe_width] if use_visual else None
            ),
            "init_mode": args.init_mode,
            "sh_degree": args.sh_degree,
            "bc_episodes": args.bc_episodes,
            "bc_expert": args.bc_expert if args.bc_episodes > 0 else None,
            "total_timesteps": args.total_timesteps,
            "finetune_perfgs_episodes": args.finetune_perfgs_episodes,
            "seed": args.seed,
        }
        save_path = trainer.save(args.save_path, metadata=metadata)
        print(
            f"[MultiScene:{args.arch}] Saved checkpoint to {save_path} "
            f"({time.perf_counter() - t0:.2f}s total)"
        )
    finally:
        for gt in gpu_trainers:
            gt.close()
        if shared_device is not None:
            try:
                shared_device.close()
            except RuntimeError:
                pass
        for mt in mock_trainers:
            mt.close()


if __name__ == "__main__":
    main()
