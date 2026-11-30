"""CLI entrypoint for the Viewfinder-GS fixed-budget benchmark Arena."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from viewfinder_gs.arena.runner import run_arena
from viewfinder_gs.env.registry import discover_models


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m viewfinder_gs.arena.cli",
        description="Run fixed-seed, fixed-budget Active View Planning benchmarks.",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Path to COLMAP scene directory (e.g. datasets/tandt/truck)",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["random", "farthest", "coverage"],
        help=(
            "Policy specs: random, farthest, coverage, uncertainty, "
            "attention:<ckpt.pt>, visual:<ckpt.pt>, or ppo:<ckpt.zip>"
        ),
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional directory of trained checkpoints (.pt/.zip) to auto-discover and append to --policies",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=15,
        help="Number of views to select per episode (default: 15)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Random seeds to evaluate each policy on (default: 0)",
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "perf-gs"],
        default="mock",
        help="Training backend (default: mock)",
    )
    parser.add_argument(
        "--out",
        default="outputs/arena",
        help="Output directory for tapes, progress PNG strips, and leaderboard",
    )
    parser.add_argument(
        "--steps-per-view",
        type=int,
        default=40,
        help="Gaussian Splatting iterations per added view (default: 40)",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=None,
        help="Initial Gaussian Splatting iterations on reset (defaults to --steps-per-view)",
    )
    parser.add_argument(
        "--init-mode",
        choices=["colmap", "random_cloud"],
        default="colmap",
        help="3DGS initialization mode for perf-gs backend (default: colmap)",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=0,
        help="Spherical harmonics degree for perf-gs backend (default: 0)",
    )
    parser.add_argument(
        "--eval-subsample",
        type=int,
        default=None,
        help="Optional subsample count of held-out eval views evaluated per step",
    )
    parser.add_argument(
        "--include-recon-features",
        action="store_true",
        help="Include zero-leakage 3DGS visibility features in observations (14-dim)",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=4,
        help="Image downsample factor (default: 4)",
    )
    parser.add_argument(
        "--holdout-stride",
        type=int,
        default=8,
        help="Holdout eval camera stride (default: 8)",
    )
    parser.add_argument(
        "--max-splats",
        type=int,
        default=250_000,
        help="Maximum Gaussian splats budget (default: 250000)",
    )
    parser.add_argument(
        "--travel-cost-weight",
        type=float,
        default=0.0,
        help="Reward penalty per normalized travel unit (default: 0.0)",
    )
    parser.add_argument(
        "--milestones",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit step milestones for rendered progress strips (e.g. 1 5 10 15)",
    )
    parser.add_argument(
        "--no-strips",
        action="store_true",
        help="Skip rendering visual progress strip PNGs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policies: list[str] = list(args.policies)
    if args.models_dir:
        for entry in discover_models(args.models_dir):
            if entry.spec not in policies:
                policies.append(entry.spec)

    result = run_arena(
        scene_path=args.scene,
        policies=policies,
        budget=args.budget,
        seeds=args.seeds,
        backend=args.backend,
        out_dir=args.out,
        steps_per_view=args.steps_per_view,
        init_steps=args.init_steps,
        downsample=args.downsample,
        holdout_stride=args.holdout_stride,
        max_splats=args.max_splats,
        travel_cost_weight=args.travel_cost_weight,
        init_mode=args.init_mode,
        sh_degree=args.sh_degree,
        eval_subsample=args.eval_subsample,
        include_recon_features=args.include_recon_features,
        save_strips=not args.no_strips,
        render_milestones=args.milestones,
    )
    print(result.leaderboard_text)
    if args.out:
        print(
            f"\nSaved {len(result.tape_paths)} tape(s) and "
            f"{len(result.strip_paths)} progress strip(s) to {args.out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
