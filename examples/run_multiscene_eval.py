"""Multi-Scene Visual vs. Geometry Zero-Shot Benchmark for Viewfinder-GS.

Evaluates 7 policies across 3 paired seeds (`0, 1, 2`) on real Vulkan/MoltenVK `perf-gs`
under the zero-prior `init_mode="random_cloud"`, `sh_degree=1` regime:
  - Heuristics: `random`, `farthest`, `coverage`, `uncertainty`
  - Geometry-only multi-scene RL: `attention_ppo_multiscene` (lambda=0.0)
  - Vision-conditioned multi-scene RL: `visual_ppo_multiscene` (lambda=0.0)
  - Travel-aware vision-conditioned multi-scene RL: `visual_ppo_travel` (lambda=0.25)

Scenes evaluated:
  - Unseen Zero-Shot: `datasets/tandt/train` (never touched during training)
  - Indoor Room:      `datasets/db/playroom`
  - Outdoor Object:   `datasets/tandt/truck`

Outputs raw EpisodeTape JSONs, `summary.json`, and publication-grade PNG figures
(PSNR/SSIM curves, PSNR-Travel Pareto frontiers, and side-by-side held-out render strips)
under `--out-dir` (default: `outputs/multiscene`).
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
from viewfinder_gs.core import IncrementalGSTrainer, SceneBundle
from viewfinder_gs.env import (
    AttentionPointerPolicy,
    BasePolicy,
    CoverageHeuristicPolicy,
    FarthestViewPolicy,
    RandomPolicy,
    UncertaintyHeuristicPolicy,
    ViewfinderEnv,
    VisualPointerPolicy,
)

POLICY_ORDER = [
    "random",
    "farthest",
    "coverage",
    "uncertainty",
    "attention_ppo_multiscene",
    "visual_ppo_multiscene",
    "visual_ppo_travel",
]

STRIP_POLICY_ORDER = [
    "random",
    "coverage",
    "uncertainty",
    "attention_ppo_multiscene",
    "visual_ppo_multiscene",
    "visual_ppo_travel",
]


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
            "include_visual_probes": bool(env.include_visual_probes),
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


def _save_tapes(tapes: Sequence[EpisodeTape], tapes_dir: Path) -> list[str]:
    tapes_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for tape in tapes:
        dest = tapes_dir / f"{tape.policy_name}_seed{tape.seed}.json"
        tape.save(dest)
        paths.append(str(dest))
    return paths


def _analyze_scene(
    tapes: Sequence[EpisodeTape],
    *,
    travel_cost_weight: float,
) -> dict[str, Any]:
    """Compute quality/travel summaries and paired bootstrap comparisons."""
    summaries_psnr = summarize_policies(
        tapes,
        travel_cost_weight=travel_cost_weight,
        n_resamples=2000,
        seed=42,
        sort_by="final_psnr",
    )
    summaries_comp = summarize_policies(
        tapes,
        travel_cost_weight=travel_cost_weight,
        n_resamples=2000,
        seed=43,
        sort_by="composite_score",
    )

    visual_vs_baselines_psnr = [
        compare_policies_paired(
            tapes,
            policy_name="visual_ppo_multiscene",
            baseline_name=b,
            metric="final_psnr",
            travel_cost_weight=0.0,
            n_resamples=2000,
            seed=100 + i,
        ).to_dict()
        for i, b in enumerate(["attention_ppo_multiscene", "random", "farthest", "coverage", "uncertainty"])
    ]
    visual_vs_baselines_auc = [
        compare_policies_paired(
            tapes,
            policy_name="visual_ppo_multiscene",
            baseline_name=b,
            metric="psnr_auc",
            travel_cost_weight=0.0,
            n_resamples=2000,
            seed=200 + i,
        ).to_dict()
        for i, b in enumerate(["attention_ppo_multiscene", "random", "farthest", "coverage", "uncertainty"])
    ]
    travel_vs_baselines_comp = [
        compare_policies_paired(
            tapes,
            policy_name="visual_ppo_travel",
            baseline_name=b,
            metric="composite_score",
            travel_cost_weight=travel_cost_weight,
            n_resamples=2000,
            seed=300 + i,
        ).to_dict()
        for i, b in enumerate(
            ["random", "farthest", "coverage", "uncertainty", "attention_ppo_multiscene", "visual_ppo_multiscene"]
        )
    ]
    travel_vs_baselines_dist = [
        compare_policies_paired(
            tapes,
            policy_name="visual_ppo_travel",
            baseline_name=b,
            metric="total_travel",
            travel_cost_weight=travel_cost_weight,
            higher_is_better=False,
            n_resamples=2000,
            seed=400 + i,
        ).to_dict()
        for i, b in enumerate(["coverage", "uncertainty", "attention_ppo_multiscene", "visual_ppo_multiscene"])
    ]

    return {
        "travel_cost_weight": float(travel_cost_weight),
        "summaries_by_psnr": [s.to_dict() for s in summaries_psnr],
        "summaries_by_composite": [s.to_dict() for s in summaries_comp],
        "paired_visual_vs_baselines_psnr": visual_vs_baselines_psnr,
        "paired_visual_vs_baselines_auc": visual_vs_baselines_auc,
        "paired_travel_vs_baselines_composite": travel_vs_baselines_comp,
        "paired_travel_vs_baselines_travel": travel_vs_baselines_dist,
    }


def _evaluate_scene(
    scene_path: str,
    *,
    seeds: Sequence[int],
    budget: int,
    steps_per_view: int,
    init_mode: str,
    sh_degree: int,
    downsample: int,
    holdout_stride: int,
    max_splats: int,
    travel_cost: float,
    visual_probe_k: int,
    visual_probe_size: tuple[int, int],
    attention_ckpt: Path,
    visual_ckpt: Path,
    visual_travel_ckpt: Path,
) -> tuple[SceneBundle, list[EpisodeTape], dict[str, tuple[np.ndarray, float]], int]:
    """Evaluate all 7 policies on a single scene using one persistent GPU trainer."""
    scene = SceneBundle.load(
        scene_path,
        downsample=downsample,
        holdout_stride=holdout_stride,
        load_images=True,
    )
    eval_cam = int(scene.eval_indices[0])
    gpu_trainer = IncrementalGSTrainer(
        scene,
        max_splats=max_splats,
        init_mode=init_mode,
        sh_degree=sh_degree,
        stream_targets=True,
    )

    base_env = ViewfinderEnv(
        scene=scene,
        trainer=gpu_trainer,
        backend="perf-gs",
        budget=budget,
        steps_per_view=steps_per_view,
        init_steps=steps_per_view,
        travel_cost_weight=0.0,
        max_splats=max_splats,
        include_recon_features=True,
        include_visual_probes=False,
    )
    visual_env = ViewfinderEnv(
        scene=scene,
        trainer=gpu_trainer,
        backend="perf-gs",
        budget=budget,
        steps_per_view=steps_per_view,
        init_steps=steps_per_view,
        travel_cost_weight=0.0,
        max_splats=max_splats,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=visual_probe_k,
        visual_probe_size=visual_probe_size,
    )
    visual_travel_env = ViewfinderEnv(
        scene=scene,
        trainer=gpu_trainer,
        backend="perf-gs",
        budget=budget,
        steps_per_view=steps_per_view,
        init_steps=steps_per_view,
        travel_cost_weight=travel_cost,
        max_splats=max_splats,
        include_recon_features=True,
        include_visual_probes=True,
        visual_probe_k=visual_probe_k,
        visual_probe_size=visual_probe_size,
    )

    policy_runs: list[tuple[str, BasePolicy, ViewfinderEnv]] = [
        ("random", RandomPolicy(seed=int(seeds[0])), base_env),
        ("farthest", FarthestViewPolicy(), base_env),
        ("coverage", CoverageHeuristicPolicy(), base_env),
        ("uncertainty", UncertaintyHeuristicPolicy(), base_env),
        (
            "attention_ppo_multiscene",
            AttentionPointerPolicy(attention_ckpt, deterministic=True, name="attention_ppo_multiscene"),
            base_env,
        ),
        (
            "visual_ppo_multiscene",
            VisualPointerPolicy(visual_ckpt, deterministic=True, name="visual_ppo_multiscene"),
            visual_env,
        ),
        (
            "visual_ppo_travel",
            VisualPointerPolicy(visual_travel_ckpt, deterministic=True, name="visual_ppo_travel"),
            visual_travel_env,
        ),
    ]

    tapes: list[EpisodeTape] = []
    renders: dict[str, tuple[np.ndarray, float]] = {}

    try:
        for name, pol, env in policy_runs:
            for seed in seeds:
                t0 = time.perf_counter()
                capture = eval_cam if seed == seeds[0] else None
                tape, ren = _run_eval_episode(
                    env,
                    pol,
                    seed=int(seed),
                    policy_name=name,
                    capture_eval_cam=capture,
                )
                tapes.append(tape)
                if ren is not None:
                    renders[name] = (ren, tape.final_psnr)
                comp = tape.final_psnr - travel_cost * float(tape.metadata["total_travel_norm"])
                print(
                    f"[eval:{scene.name}] {name:<25} seed={seed} | "
                    f"PSNR={tape.final_psnr:5.2f} dB | SSIM={tape.final_ssim:.4f} | "
                    f"travel={tape.metadata['total_travel_norm']:5.2f} | "
                    f"score={comp:5.2f} | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    finally:
        base_env.close()
        visual_env.close()
        visual_travel_env.close()
        gpu_trainer.close()

    return scene, tapes, renders, eval_cam


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Multi-Scene Visual vs. Geometry Zero-Shot Benchmark."
    )
    parser.add_argument(
        "--eval-scenes",
        nargs="+",
        default=[
            "datasets/tandt/train",
            "datasets/db/playroom",
            "datasets/tandt/truck",
        ],
        help="Scenes to evaluate (default: train [zero-shot], playroom, truck).",
    )
    parser.add_argument(
        "--attention-ckpt",
        type=str,
        default="outputs/models/attention_ppo_multiscene.pt",
        help="Path to multi-scene AttentionPointerNet checkpoint.",
    )
    parser.add_argument(
        "--visual-ckpt",
        type=str,
        default="outputs/models/visual_ppo_multiscene.pt",
        help="Path to multi-scene VisualPointerNet (lambda=0.0) checkpoint.",
    )
    parser.add_argument(
        "--visual-travel-ckpt",
        type=str,
        default="outputs/models/visual_ppo_travel.pt",
        help="Path to multi-scene travel-aware VisualPointerNet (lambda=0.25) checkpoint.",
    )
    parser.add_argument("--out-dir", type=str, default="outputs/multiscene")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int, default=15)
    parser.add_argument("--steps-per-view", type=int, default=80)
    parser.add_argument("--init-mode", type=str, default="random_cloud")
    parser.add_argument("--sh-degree", type=int, default=1)
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--holdout-stride", type=int, default=8)
    parser.add_argument("--max-splats", type=int, default=200_000)
    parser.add_argument("--travel-cost", type=float, default=0.25)
    parser.add_argument("--visual-probe-k", type=int, default=12)
    parser.add_argument("--visual-probe-height", type=int, default=36)
    parser.add_argument("--visual-probe-width", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds]
    attention_ckpt = Path(args.attention_ckpt)
    visual_ckpt = Path(args.visual_ckpt)
    visual_travel_ckpt = Path(args.visual_travel_ckpt)
    probe_size = (int(args.visual_probe_height), int(args.visual_probe_width))

    scene_labels = {
        "train": "Unseen Zero-Shot: train",
        "playroom": "Indoor Room: playroom",
        "truck": "Outdoor Object: truck",
        "drjohnson": "Indoor Room: drjohnson",
    }

    scenes_meta: dict[str, Any] = {}
    results_by_scene: dict[str, Any] = {}
    figures: dict[str, str] = {}

    for scene_path in args.eval_scenes:
        print(f"\n[multiscene] Evaluating scene: {scene_path}", flush=True)
        scene, tapes, renders, eval_cam = _evaluate_scene(
            scene_path,
            seeds=seeds,
            budget=args.budget,
            steps_per_view=args.steps_per_view,
            init_mode=args.init_mode,
            sh_degree=args.sh_degree,
            downsample=args.downsample,
            holdout_stride=args.holdout_stride,
            max_splats=args.max_splats,
            travel_cost=args.travel_cost,
            visual_probe_k=args.visual_probe_k,
            visual_probe_size=probe_size,
            attention_ckpt=attention_ckpt,
            visual_ckpt=visual_ckpt,
            visual_travel_ckpt=visual_travel_ckpt,
        )
        gt = scene.get_target_srgb(eval_cam)

        _save_tapes(tapes, out_dir / scene.name / "tapes")
        results_by_scene[scene.name] = _analyze_scene(
            tapes,
            travel_cost_weight=args.travel_cost,
        )
        scenes_meta[scene.name] = {
            "scene_dir": str(scene.scene_dir),
            "n_cameras": int(scene.n_cameras),
            "n_candidates": int(scene.n_candidates),
            "n_eval": int(scene.n_eval),
            "width": int(scene.width),
            "height": int(scene.height),
            "scene_extent": float(scene.scene_extent),
            "eval_cam_for_strip": int(eval_cam),
        }

        label = scene_labels.get(scene.name, scene.name)
        n_seeds = len(seeds)

        figures[f"{scene.name}_curves"] = str(
            plot_psnr_ssim_curves(
                tapes,
                fig_dir / f"{scene.name}_psnr_ssim.png",
                title=f"Multi-Scene Study ({label}, N={scene.n_candidates}, {n_seeds} seeds)",
                band="ci95",
                policy_order=POLICY_ORDER,
            )
        )
        figures[f"{scene.name}_pareto"] = str(
            plot_pareto_frontier(
                tapes,
                fig_dir / f"{scene.name}_pareto.png",
                travel_cost_weight=args.travel_cost,
                title=f"PSNR vs. Normalized Travel Pareto ({label}, λ={args.travel_cost})",
                policy_order=POLICY_ORDER,
            )
        )
        figures[f"{scene.name}_render_strip"] = str(
            render_policy_comparison_strip(
                gt,
                [
                    (p, renders[p][0], renders[p][1])
                    for p in STRIP_POLICY_ORDER
                    if p in renders
                ],
                fig_dir / f"{scene.name}_render_strip.png",
                title=(
                    f"Held-Out Render & 4x L1 Error — {label} "
                    f"(eval_cam={eval_cam}, seed={seeds[0]})"
                ),
                error_amplification=4.0,
            )
        )

    summary_payload: dict[str, Any] = {
        "protocol": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "backend": "perf-gs",
            "init_mode": args.init_mode,
            "sh_degree": int(args.sh_degree),
            "budget": int(args.budget),
            "steps_per_view": int(args.steps_per_view),
            "downsample": int(args.downsample),
            "holdout_stride": int(args.holdout_stride),
            "max_splats": int(args.max_splats),
            "include_recon_features": True,
            "visual_probe_k": int(args.visual_probe_k),
            "visual_probe_size": list(probe_size),
            "travel_cost_weight": float(args.travel_cost),
            "seeds": seeds,
            "train_scenes": [
                "datasets/tandt/truck",
                "datasets/db/playroom",
                "datasets/db/drjohnson",
            ],
            "eval_scenes": list(args.eval_scenes),
            "checkpoints": {
                "attention_ppo_multiscene": str(attention_ckpt),
                "visual_ppo_multiscene": str(visual_ckpt),
                "visual_ppo_travel": str(visual_travel_ckpt),
            },
            "total_wall_time_s": float(time.perf_counter() - t_start),
        },
        "scenes": scenes_meta,
        "results": results_by_scene,
        "figures": figures,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[multiscene] Done in {time.perf_counter() - t_start:.1f}s. "
        f"Summary saved to {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
