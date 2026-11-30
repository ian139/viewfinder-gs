"""Reproducible real-GPU empirical benchmark suite for Viewfinder-GS.

Runs two 5-seed experiments on real Vulkan/MoltenVK `perf-gs`:
  - Experiment 1 (Pure Quality, travel_cost=0.0):
      Train AttentionPPO (Stage-1 MockGSTrainer + Stage-2 real perf-gs fine-tuning) on `truck`,
      then evaluate `random`, `farthest`, `coverage`, `uncertainty`, and `attention_ppo` on
      both in-distribution `truck` (N=219) and zero-shot unseen `train` (N=263).
  - Experiment 2 (Travel-Budgeted Photographer, travel_cost=0.25):
      Train travel-aware AttentionPPO on `truck` and evaluate all policies on both `truck`
      and zero-shot `train` for raw PSNR, normalized travel distance, composite return
      (PSNR - 0.25 * travel_norm), and Pareto optimality.

Outputs checkpoints, raw EpisodeTape JSONs, publication-grade PNG curves/Pareto/render-error
strips, and `summary.json` under `--out-dir` (default: `outputs/empirical`).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from viewfinder_gs.arena import (
    EpisodeTape,
    StepRecord,
    compare_policies_paired,
    plot_pareto_frontier,
    plot_psnr_ssim_curves,
    render_policy_comparison_strip,
    summarize_policies,
)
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
)


def _run_eval_episode(
    env: ViewfinderEnv,
    policy: BasePolicy,
    *,
    seed: int,
    policy_name: str,
    capture_eval_cam: int | None = None,
) -> tuple[EpisodeTape, np.ndarray | None]:
    """Run one deterministic-seed episode and optionally capture final held-out render."""
    policy.reset(seed=seed)
    obs, info = env.reset(seed=seed)
    scene = env.scene

    cam_idx0 = int(info["chosen_cam_idx"])
    tape = EpisodeTape(
        scene=scene.name,
        backend=env.backend,
        policy_name=policy_name,
        seed=int(seed),
        budget=int(env.budget),
        metadata={
            "scene_dir": str(scene.scene_dir),
            "n_candidates": int(scene.n_candidates),
            "n_eval": int(scene.n_eval),
            "scene_extent": float(scene.scene_extent),
            "steps_per_view": int(env.steps_per_view),
            "initial_views": int(env.initial_views),
            "downsample": int(scene.downsample),
            "holdout_stride": int(scene.holdout_stride),
            "travel_cost_weight": float(env.travel_cost_weight),
            "include_recon_features": bool(env.include_recon_features),
            "eval_indices": [int(i) for i in scene.eval_indices],
        },
    )
    tape.append(
        StepRecord(
            step=0,
            chosen_cam_idx=cam_idx0,
            camera_pos=[float(v) for v in scene.camera_centers[cam_idx0].tolist()],
            psnr=float(info["psnr"]),
            ssim=float(info["ssim"]),
            delta_psnr=0.0,
            travel_dist=0.0,
            n_gaussians=int(info["n_gaussians"]),
            step_time_s=float(info["step_time_s"]),
            action_idx=int(info["chosen_action"]) if "chosen_action" in info else None,
            reward=0.0,
        )
    )

    terminated = False
    truncated = False
    last_info = info
    while not (terminated or truncated):
        mask = env.action_masks()
        action = int(policy.select_action(obs, mask))
        obs, reward, terminated, truncated, last_info = env.step(action)
        cam_idx = int(last_info["chosen_cam_idx"])
        tape.append(
            StepRecord(
                step=int(last_info["step"]),
                chosen_cam_idx=cam_idx,
                camera_pos=[float(v) for v in scene.camera_centers[cam_idx].tolist()],
                psnr=float(last_info["psnr"]),
                ssim=float(last_info["ssim"]),
                delta_psnr=float(last_info["delta_psnr"]),
                travel_dist=float(last_info["travel_dist"]),
                n_gaussians=int(last_info["n_gaussians"]),
                step_time_s=float(last_info["step_time_s"]),
                action_idx=action,
                reward=float(reward),
            )
        )

    tape.metadata["total_travel_norm"] = float(last_info.get("cumulative_travel_norm", 0.0))
    tape.finalize()

    rendered: np.ndarray | None = None
    if capture_eval_cam is not None:
        rendered = env.trainer.render_view(int(capture_eval_cam))
    return tape, rendered


def _clone_tape_with_travel_cost(
    tape: EpisodeTape,
    *,
    travel_cost_weight: float,
    policy_name: str | None = None,
) -> EpisodeTape:
    """Create a self-contained copy of an EpisodeTape with recomputed travel-penalized rewards."""
    extent = float(tape.metadata.get("scene_extent", 1.0))
    new_steps: list[StepRecord] = []
    for s in tape.steps:
        travel_norm = float(s.travel_dist) / max(1e-9, extent)
        new_reward = 0.0 if s.step == 0 else float(s.delta_psnr - travel_cost_weight * travel_norm)
        new_steps.append(
            StepRecord(
                step=s.step,
                chosen_cam_idx=s.chosen_cam_idx,
                camera_pos=list(s.camera_pos),
                psnr=s.psnr,
                ssim=s.ssim,
                delta_psnr=s.delta_psnr,
                travel_dist=s.travel_dist,
                n_gaussians=s.n_gaussians,
                step_time_s=s.step_time_s,
                action_idx=s.action_idx,
                reward=new_reward,
            )
        )
    meta = dict(tape.metadata)
    meta["travel_cost_weight"] = float(travel_cost_weight)
    cloned = EpisodeTape(
        scene=tape.scene,
        backend=tape.backend,
        policy_name=policy_name or tape.policy_name,
        seed=tape.seed,
        budget=tape.budget,
        steps=new_steps,
        metadata=meta,
    )
    cloned.finalize()
    return cloned


def _train_attention_model(
    scene: SceneBundle,
    gpu_trainer: IncrementalGSTrainer,
    *,
    travel_cost: float,
    budget: int,
    steps_per_view: int,
    max_splats: int,
    include_recon_features: bool,
    stage1_timesteps: int,
    finetune_episodes: int,
    save_path: Path,
    seed: int,
) -> dict[str, Any]:
    """Two-stage AttentionPPO training: Stage-1 MockGSTrainer + Stage-2 real perf-gs."""
    t0 = time.perf_counter()
    mock_trainer = MockGSTrainer(scene, max_splats=max_splats)
    try:
        stage1_env = ViewfinderEnv(
            scene=scene,
            trainer=mock_trainer,
            backend="mock",
            budget=budget,
            steps_per_view=steps_per_view,
            travel_cost_weight=travel_cost,
            max_splats=max_splats,
            include_recon_features=include_recon_features,
        )
        config = PPOConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            lr=2e-3,
            ent_coef=0.001,
            n_steps=max(budget, min(240, stage1_timesteps)),
            batch_size=min(60, max(budget, min(240, stage1_timesteps))),
            n_epochs=6,
            seed=seed,
        )
        ppo = AttentionPPOTrainer(
            feat_dim=stage1_env.candidate_feature_dim,
            config=config,
        )
        print(
            f"[train] AttentionPPO (lambda={travel_cost}) Stage-1 MockGSTrainer "
            f"for {stage1_timesteps} steps (F={stage1_env.candidate_feature_dim})..."
        )
        ppo.train(stage1_env, total_timesteps=stage1_timesteps, log_interval=10)
        stage1_s = time.perf_counter() - t0
    finally:
        mock_trainer.close()

    ft_s = 0.0
    ft_hist: list[dict[str, float]] = []
    if finetune_episodes > 0:
        t_ft = time.perf_counter()
        ft_env = ViewfinderEnv(
            scene=scene,
            trainer=gpu_trainer,
            backend="perf-gs",
            budget=budget,
            steps_per_view=steps_per_view,
            travel_cost_weight=travel_cost,
            max_splats=max_splats,
            include_recon_features=include_recon_features,
        )
        print(
            f"[train] AttentionPPO (lambda={travel_cost}) Stage-2 real perf-gs fine-tuning "
            f"for {finetune_episodes} episodes (steps_per_view={steps_per_view})..."
        )
        ft_hist = ppo.finetune(
            ft_env,
            n_episodes=finetune_episodes,
            lr=1e-4,
            update_every_episodes=min(2, finetune_episodes),
        )
        ft_s = time.perf_counter() - t_ft
        ft_env.close()

    saved = ppo.save(
        save_path,
        metadata={
            "scene": scene.name,
            "n_candidates_train": int(scene.n_candidates),
            "budget": int(budget),
            "steps_per_view": int(steps_per_view),
            "travel_cost": float(travel_cost),
            "include_recon_features": bool(include_recon_features),
            "stage1_timesteps": int(stage1_timesteps),
            "finetune_perfgs_episodes": int(finetune_episodes),
            "seed": int(seed),
        },
    )
    total_s = time.perf_counter() - t0
    print(
        f"[train] Saved {saved} (stage1={stage1_s:.1f}s, finetune={ft_s:.1f}s, total={total_s:.1f}s)"
    )
    return {
        "checkpoint": str(saved),
        "travel_cost": float(travel_cost),
        "stage1_timesteps": int(stage1_timesteps),
        "finetune_episodes": int(finetune_episodes),
        "stage1_time_s": float(stage1_s),
        "finetune_time_s": float(ft_s),
        "total_time_s": float(total_s),
        "finetune_history": ft_hist,
    }


def _evaluate_scene_all_policies(
    scene: SceneBundle,
    gpu_trainer: IncrementalGSTrainer,
    *,
    seeds: Sequence[int],
    budget: int,
    steps_per_view: int,
    max_splats: int,
    include_recon_features: bool,
    ckpt_quality: Path,
    ckpt_travel: Path,
    travel_cost_exp2: float,
) -> tuple[
    list[EpisodeTape],
    list[EpisodeTape],
    dict[str, tuple[np.ndarray, float]],
    dict[str, tuple[np.ndarray, float]],
    int,
]:
    """Evaluate all baseline + trained policies on one scene using one persistent GPU trainer.

    Deterministic/travel-agnostic heuristic baselines (`random`, `farthest`, `coverage`,
    `uncertainty`) are evaluated once per `(scene, seed)` and paired identically against both
    `attention_ppo` (quality, lambda=0.0) and `attention_ppo` (travel, lambda=0.25).
    """
    eval_cam = int(scene.eval_indices[0])
    base_env = ViewfinderEnv(
        scene=scene,
        trainer=gpu_trainer,
        backend="perf-gs",
        budget=budget,
        steps_per_view=steps_per_view,
        travel_cost_weight=0.0,
        max_splats=max_splats,
        include_recon_features=include_recon_features,
    )
    travel_env = ViewfinderEnv(
        scene=scene,
        trainer=gpu_trainer,
        backend="perf-gs",
        budget=budget,
        steps_per_view=steps_per_view,
        travel_cost_weight=travel_cost_exp2,
        max_splats=max_splats,
        include_recon_features=include_recon_features,
    )

    baseline_specs: list[tuple[str, BasePolicy]] = [
        ("random", RandomPolicy(seed=int(seeds[0]))),
        ("farthest", FarthestViewPolicy()),
        ("coverage", CoverageHeuristicPolicy()),
        ("uncertainty", UncertaintyHeuristicPolicy()),
    ]
    pol_quality = AttentionPointerPolicy(ckpt_quality, deterministic=True, name="attention_ppo")
    pol_travel = AttentionPointerPolicy(ckpt_travel, deterministic=True, name="attention_ppo")

    exp1_tapes: list[EpisodeTape] = []
    exp2_tapes: list[EpisodeTape] = []
    exp1_renders: dict[str, tuple[np.ndarray, float]] = {}
    exp2_renders: dict[str, tuple[np.ndarray, float]] = {}

    try:
        # 1. Heuristic baselines (identical trajectories for exp1 & exp2)
        for name, pol in baseline_specs:
            for seed in seeds:
                t0 = time.perf_counter()
                capture = eval_cam if seed == seeds[0] else None
                tape, ren = _run_eval_episode(
                    base_env,
                    pol,
                    seed=int(seed),
                    policy_name=name,
                    capture_eval_cam=capture,
                )
                exp1_tapes.append(tape)
                exp2_tapes.append(
                    _clone_tape_with_travel_cost(tape, travel_cost_weight=travel_cost_exp2)
                )
                if ren is not None:
                    exp1_renders[name] = (ren, tape.final_psnr)
                    exp2_renders[name] = (ren, tape.final_psnr)
                print(
                    f"[eval:{scene.name}] {name:<14} seed={seed} | "
                    f"PSNR={tape.final_psnr:5.2f} dB | SSIM={tape.final_ssim:.4f} | "
                    f"travel_norm={tape.metadata['total_travel_norm']:5.2f} | "
                    f"{time.perf_counter() - t0:.1f}s"
                )

        # 2. AttentionPPO (Quality, lambda=0.0)
        for seed in seeds:
            t0 = time.perf_counter()
            capture = eval_cam if seed == seeds[0] else None
            tape, ren = _run_eval_episode(
                base_env,
                pol_quality,
                seed=int(seed),
                policy_name="attention_ppo",
                capture_eval_cam=capture,
            )
            exp1_tapes.append(tape)
            if ren is not None:
                exp1_renders["attention_ppo"] = (ren, tape.final_psnr)
            print(
                f"[eval:{scene.name}] {'attn_quality':<14} seed={seed} | "
                f"PSNR={tape.final_psnr:5.2f} dB | SSIM={tape.final_ssim:.4f} | "
                f"travel_norm={tape.metadata['total_travel_norm']:5.2f} | "
                f"{time.perf_counter() - t0:.1f}s"
            )

        # 3. AttentionPPO (Travel, lambda=0.25)
        for seed in seeds:
            t0 = time.perf_counter()
            capture = eval_cam if seed == seeds[0] else None
            tape, ren = _run_eval_episode(
                travel_env,
                pol_travel,
                seed=int(seed),
                policy_name="attention_ppo",
                capture_eval_cam=capture,
            )
            exp2_tapes.append(tape)
            if ren is not None:
                exp2_renders["attention_ppo"] = (ren, tape.final_psnr)
            print(
                f"[eval:{scene.name}] {'attn_travel':<14} seed={seed} | "
                f"PSNR={tape.final_psnr:5.2f} dB | SSIM={tape.final_ssim:.4f} | "
                f"travel_norm={tape.metadata['total_travel_norm']:5.2f} | "
                f"{time.perf_counter() - t0:.1f}s"
            )
    finally:
        base_env.close()
        travel_env.close()

    return exp1_tapes, exp2_tapes, exp1_renders, exp2_renders, eval_cam


def _save_tapes(tapes: Sequence[EpisodeTape], tapes_dir: Path) -> list[str]:
    tapes_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for tape in tapes:
        dest = tapes_dir / f"{tape.policy_name}_seed{tape.seed}.json"
        tape.save(dest)
        paths.append(str(dest))
    return paths


def _analyze_block(
    tapes: Sequence[EpisodeTape],
    *,
    travel_cost_weight: float,
) -> dict[str, Any]:
    summaries = summarize_policies(
        tapes,
        travel_cost_weight=travel_cost_weight,
        n_resamples=2000,
        seed=42,
        sort_by="composite_score" if travel_cost_weight > 0 else "final_psnr",
    )
    baselines = ["random", "farthest", "coverage", "uncertainty"]
    paired_psnr = [
        compare_policies_paired(
            tapes,
            policy_name="attention_ppo",
            baseline_name=b,
            metric="final_psnr",
            travel_cost_weight=travel_cost_weight,
            n_resamples=2000,
            seed=100 + i,
        ).to_dict()
        for i, b in enumerate(baselines)
    ]
    paired_comp = [
        compare_policies_paired(
            tapes,
            policy_name="attention_ppo",
            baseline_name=b,
            metric="composite_score",
            travel_cost_weight=travel_cost_weight,
            n_resamples=2000,
            seed=200 + i,
        ).to_dict()
        for i, b in enumerate(baselines)
    ]
    paired_travel = [
        compare_policies_paired(
            tapes,
            policy_name="attention_ppo",
            baseline_name=b,
            metric="total_travel",
            travel_cost_weight=travel_cost_weight,
            higher_is_better=False,
            n_resamples=2000,
            seed=300 + i,
        ).to_dict()
        for i, b in enumerate(baselines)
    ]
    return {
        "travel_cost_weight": float(travel_cost_weight),
        "summaries": [s.to_dict() for s in summaries],
        "paired_final_psnr": paired_psnr,
        "paired_composite_score": paired_comp,
        "paired_total_travel": paired_travel,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full real-GPU Viewfinder-GS empirical benchmark suite."
    )
    parser.add_argument("--truck-scene", type=str, default="datasets/tandt/truck")
    parser.add_argument("--train-scene", type=str, default="datasets/tandt/train")
    parser.add_argument("--out-dir", type=str, default="outputs/empirical")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--budget", type=int, default=15)
    parser.add_argument("--steps-per-view", type=int, default=30)
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--holdout-stride", type=int, default=8)
    parser.add_argument("--max-splats", type=int, default=200_000)
    parser.add_argument("--travel-cost-exp2", type=float, default=0.25)
    parser.add_argument("--stage1-timesteps", type=int, default=14400)
    parser.add_argument("--finetune-episodes", type=int, default=6)
    parser.add_argument(
        "--no-recon-features",
        action="store_true",
        help="Disable 3DGS visibility features (default: enabled, F=14).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    include_recon = not args.no_recon_features
    seeds = [int(s) for s in args.seeds]
    policy_strip_order = ["random", "farthest", "coverage", "uncertainty", "attention_ppo"]
    curve_order = ["attention_ppo", "uncertainty", "coverage", "farthest", "random"]

    ckpt_quality = ckpt_dir / "attention_ppo_quality.pt"
    ckpt_travel = ckpt_dir / "attention_ppo_travel.pt"

    # ------------------------------------------------------------------
    # Phase 1: Load `truck`, train both AttentionPPO models, evaluate `truck`
    # ------------------------------------------------------------------
    print(f"[suite] Loading in-distribution scene: {args.truck_scene}")
    truck_scene = SceneBundle.load(
        args.truck_scene,
        downsample=args.downsample,
        holdout_stride=args.holdout_stride,
        load_images=True,
    )
    truck_trainer = IncrementalGSTrainer(truck_scene, max_splats=args.max_splats)
    try:
        train_quality_info = _train_attention_model(
            truck_scene,
            truck_trainer,
            travel_cost=0.0,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            max_splats=args.max_splats,
            include_recon_features=include_recon,
            stage1_timesteps=args.stage1_timesteps,
            finetune_episodes=args.finetune_episodes,
            save_path=ckpt_quality,
            seed=0,
        )
        train_travel_info = _train_attention_model(
            truck_scene,
            truck_trainer,
            travel_cost=args.travel_cost_exp2,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            max_splats=args.max_splats,
            include_recon_features=include_recon,
            stage1_timesteps=args.stage1_timesteps,
            finetune_episodes=args.finetune_episodes,
            save_path=ckpt_travel,
            seed=100,
        )
        (
            exp1_truck_tapes,
            exp2_truck_tapes,
            exp1_truck_renders,
            exp2_truck_renders,
            truck_eval_cam,
        ) = _evaluate_scene_all_policies(
            truck_scene,
            truck_trainer,
            seeds=seeds,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            max_splats=args.max_splats,
            include_recon_features=include_recon,
            ckpt_quality=ckpt_quality,
            ckpt_travel=ckpt_travel,
            travel_cost_exp2=args.travel_cost_exp2,
        )
        truck_gt = truck_scene.get_target_srgb(truck_eval_cam)
    finally:
        truck_trainer.close()

    # ------------------------------------------------------------------
    # Phase 2: Load unseen `train` scene, zero-shot evaluate all policies
    # ------------------------------------------------------------------
    print(f"[suite] Loading zero-shot unseen scene: {args.train_scene}")
    train_scene = SceneBundle.load(
        args.train_scene,
        downsample=args.downsample,
        holdout_stride=args.holdout_stride,
        load_images=True,
    )
    train_trainer = IncrementalGSTrainer(train_scene, max_splats=args.max_splats)
    try:
        (
            exp1_train_tapes,
            exp2_train_tapes,
            exp1_train_renders,
            exp2_train_renders,
            train_eval_cam,
        ) = _evaluate_scene_all_policies(
            train_scene,
            train_trainer,
            seeds=seeds,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            max_splats=args.max_splats,
            include_recon_features=include_recon,
            ckpt_quality=ckpt_quality,
            ckpt_travel=ckpt_travel,
            travel_cost_exp2=args.travel_cost_exp2,
        )
        train_gt = train_scene.get_target_srgb(train_eval_cam)
    finally:
        train_trainer.close()

    # ------------------------------------------------------------------
    # Phase 3: Persist raw EpisodeTapes & generate publication figures
    # ------------------------------------------------------------------
    _save_tapes(exp1_truck_tapes, out_dir / "exp1_quality" / "truck" / "tapes")
    _save_tapes(exp1_train_tapes, out_dir / "exp1_quality" / "train" / "tapes")
    _save_tapes(exp2_truck_tapes, out_dir / "exp2_travel" / "truck" / "tapes")
    _save_tapes(exp2_train_tapes, out_dir / "exp2_travel" / "train" / "tapes")

    figures: dict[str, str] = {}

    figures["exp1_truck_curves"] = str(
        plot_psnr_ssim_curves(
            exp1_truck_tapes,
            fig_dir / "exp1_truck_psnr_ssim.png",
            title="Exp 1 (Quality, λ=0.0) — In-Distribution: truck (N=219, 5 seeds)",
            band="ci95",
            policy_order=curve_order,
        )
    )
    figures["exp1_train_curves"] = str(
        plot_psnr_ssim_curves(
            exp1_train_tapes,
            fig_dir / "exp1_train_psnr_ssim.png",
            title="Exp 1 (Quality, λ=0.0) — Zero-Shot Transfer: train (N=263, 5 seeds)",
            band="ci95",
            policy_order=curve_order,
        )
    )
    figures["exp2_truck_curves"] = str(
        plot_psnr_ssim_curves(
            exp2_truck_tapes,
            fig_dir / "exp2_truck_psnr_ssim.png",
            title=f"Exp 2 (Travel, λ={args.travel_cost_exp2}) — In-Distribution: truck (5 seeds)",
            band="ci95",
            policy_order=curve_order,
        )
    )
    figures["exp2_train_curves"] = str(
        plot_psnr_ssim_curves(
            exp2_train_tapes,
            fig_dir / "exp2_train_psnr_ssim.png",
            title=f"Exp 2 (Travel, λ={args.travel_cost_exp2}) — Zero-Shot Transfer: train (5 seeds)",
            band="ci95",
            policy_order=curve_order,
        )
    )
    figures["exp2_truck_pareto"] = str(
        plot_pareto_frontier(
            exp2_truck_tapes,
            fig_dir / "exp2_truck_pareto.png",
            travel_cost_weight=args.travel_cost_exp2,
            title="Exp 2 — PSNR vs. Normalized Travel Pareto Frontier (truck, 5 seeds)",
            policy_order=curve_order,
        )
    )
    figures["exp2_train_pareto"] = str(
        plot_pareto_frontier(
            exp2_train_tapes,
            fig_dir / "exp2_train_pareto.png",
            travel_cost_weight=args.travel_cost_exp2,
            title="Exp 2 — Zero-Shot PSNR vs. Normalized Travel Pareto Frontier (train, 5 seeds)",
            policy_order=curve_order,
        )
    )

    figures["exp1_truck_render_strip"] = str(
        render_policy_comparison_strip(
            truck_gt,
            [
                (p, exp1_truck_renders[p][0], exp1_truck_renders[p][1])
                for p in policy_strip_order
                if p in exp1_truck_renders
            ],
            fig_dir / "exp1_truck_render_strip.png",
            title=f"Exp 1 (Quality) Held-Out Render & 4x L1 Error — truck (eval_cam={truck_eval_cam}, seed={seeds[0]})",
            error_amplification=4.0,
        )
    )
    figures["exp1_train_render_strip"] = str(
        render_policy_comparison_strip(
            train_gt,
            [
                (p, exp1_train_renders[p][0], exp1_train_renders[p][1])
                for p in policy_strip_order
                if p in exp1_train_renders
            ],
            fig_dir / "exp1_train_render_strip.png",
            title=f"Exp 1 (Quality) Zero-Shot Held-Out Render & 4x L1 Error — train (eval_cam={train_eval_cam}, seed={seeds[0]})",
            error_amplification=4.0,
        )
    )
    figures["exp2_truck_render_strip"] = str(
        render_policy_comparison_strip(
            truck_gt,
            [
                (p, exp2_truck_renders[p][0], exp2_truck_renders[p][1])
                for p in policy_strip_order
                if p in exp2_truck_renders
            ],
            fig_dir / "exp2_truck_render_strip.png",
            title=f"Exp 2 (Travel λ={args.travel_cost_exp2}) Held-Out Render & 4x L1 Error — truck (eval_cam={truck_eval_cam}, seed={seeds[0]})",
            error_amplification=4.0,
        )
    )
    figures["exp2_train_render_strip"] = str(
        render_policy_comparison_strip(
            train_gt,
            [
                (p, exp2_train_renders[p][0], exp2_train_renders[p][1])
                for p in policy_strip_order
                if p in exp2_train_renders
            ],
            fig_dir / "exp2_train_render_strip.png",
            title=f"Exp 2 (Travel λ={args.travel_cost_exp2}) Zero-Shot Render & 4x L1 Error — train (eval_cam={train_eval_cam}, seed={seeds[0]})",
            error_amplification=4.0,
        )
    )

    summary_payload: dict[str, Any] = {
        "protocol": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "backend": "perf-gs",
            "budget": int(args.budget),
            "steps_per_view": int(args.steps_per_view),
            "downsample": int(args.downsample),
            "holdout_stride": int(args.holdout_stride),
            "max_splats": int(args.max_splats),
            "include_recon_features": bool(include_recon),
            "seeds": seeds,
            "truck_candidates": int(truck_scene.n_candidates),
            "truck_eval": int(truck_scene.n_eval),
            "truck_extent": float(truck_scene.scene_extent),
            "train_candidates": int(train_scene.n_candidates),
            "train_eval": int(train_scene.n_eval),
            "train_extent": float(train_scene.scene_extent),
            "total_wall_time_s": float(time.perf_counter() - t_start),
        },
        "training": {
            "quality": train_quality_info,
            "travel": train_travel_info,
        },
        "exp1_quality": {
            "truck": _analyze_block(exp1_truck_tapes, travel_cost_weight=0.0),
            "train": _analyze_block(exp1_train_tapes, travel_cost_weight=0.0),
        },
        "exp2_travel": {
            "truck": _analyze_block(exp2_truck_tapes, travel_cost_weight=args.travel_cost_exp2),
            "train": _analyze_block(exp2_train_tapes, travel_cost_weight=args.travel_cost_exp2),
        },
        "figures": figures,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[suite] Done in {time.perf_counter() - t_start:.1f}s. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
