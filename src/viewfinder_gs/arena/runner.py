"""Fixed-seed, fixed-budget Arena evaluation runner, progress strip renderer, and leaderboard."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

from viewfinder_gs.arena.tape import EpisodeTape, StepRecord
from viewfinder_gs.core import (
    GSTrainer,
    IncrementalGSTrainer,
    MockGSTrainer,
    SceneBundle,
)
from viewfinder_gs.env import BasePolicy, ViewfinderEnv, make_policy


@dataclass(frozen=True)
class PolicyStats:
    """Aggregated Arena statistics for one policy across seeds."""

    policy_name: str
    n_episodes: int
    mean_final_psnr: float
    std_final_psnr: float
    mean_psnr_auc: float
    std_psnr_auc: float
    mean_final_ssim: float
    mean_total_travel: float
    mean_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "n_episodes": int(self.n_episodes),
            "mean_final_psnr": float(self.mean_final_psnr),
            "std_final_psnr": float(self.std_final_psnr),
            "mean_psnr_auc": float(self.mean_psnr_auc),
            "std_psnr_auc": float(self.std_psnr_auc),
            "mean_final_ssim": float(self.mean_final_ssim),
            "mean_total_travel": float(self.mean_total_travel),
            "mean_time_s": float(self.mean_time_s),
        }


@dataclass
class ArenaResult:
    """Full output of an Arena benchmark run."""

    scene: str
    backend: str
    budget: int
    seeds: list[int]
    tapes: list[EpisodeTape]
    tape_paths: list[Path]
    strip_paths: list[Path]
    leaderboard_rows: list[PolicyStats]
    leaderboard_markdown: str
    leaderboard_text: str


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return slug.strip("_") or "policy"


def default_milestones(budget: int) -> list[int]:
    """Choose milestone steps for progress strip rendering given an episode budget."""
    b = max(1, int(budget))
    if b <= 4:
        return list(range(1, b + 1))
    candidates = [1, 5, 10, 15, b]
    milestones = sorted({m for m in candidates if 1 <= m <= b})
    if len(milestones) < 3 and b >= 3:
        milestones = sorted({1, max(2, b // 2), b})
    return milestones


def render_progress_strip(
    frames: Sequence[tuple[int, float, np.ndarray]],
    out_path: str | Path,
    *,
    gt_image: np.ndarray | None = None,
    title: str = "",
) -> Path:
    """Stitch milestone held-out renders (+ optional ground truth) into a labeled PNG strip."""
    if not frames:
        raise ValueError("Cannot render progress strip with zero frames.")

    tiles: list[tuple[str, Image.Image]] = []
    for step, psnr, rgb in frames:
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")
        img_u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        tiles.append((f"Step {step} | {psnr:.2f} dB", Image.fromarray(img_u8, mode="RGB")))

    if gt_image is not None:
        gt_arr = np.asarray(gt_image, dtype=np.float32)
        if gt_arr.ndim == 3 and gt_arr.shape[2] == 3:
            gt_u8 = np.clip(np.rint(gt_arr * 255.0), 0, 255).astype(np.uint8)
            tiles.append(("Held-out GT", Image.fromarray(gt_u8, mode="RGB")))

    tile_w, tile_h = tiles[0][1].size
    pad = 8
    header_h = 26
    title_h = 24 if title else 0

    total_w = len(tiles) * tile_w + (len(tiles) + 1) * pad
    total_h = title_h + header_h + tile_h + 2 * pad

    canvas = Image.new("RGB", (total_w, total_h), color=(14, 18, 30))
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((pad, 6), title, fill=(230, 238, 252))

    y_label = title_h + pad
    y_img = y_label + header_h
    for idx, (label, img) in enumerate(tiles):
        x = pad + idx * (tile_w + pad)
        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        draw.rectangle([x, y_label, x + tile_w, y_img - 2], fill=(24, 34, 56))
        draw.text((x + 6, y_label + 6), label, fill=(248, 250, 252))
        canvas.paste(img, (x, y_img))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")
    return dest


def aggregate_leaderboard(tapes: Sequence[EpisodeTape]) -> list[PolicyStats]:
    """Aggregate per-policy metrics across seeds and sort by final PSNR (then PSNR AUC)."""
    grouped: dict[str, list[EpisodeTape]] = defaultdict(list)
    for tape in tapes:
        grouped[tape.policy_name].append(tape)

    rows: list[PolicyStats] = []
    for policy_name, policy_tapes in grouped.items():
        final_psnrs = np.array([t.final_psnr for t in policy_tapes], dtype=np.float64)
        psnr_aucs = np.array([t.psnr_auc for t in policy_tapes], dtype=np.float64)
        final_ssims = np.array([t.final_ssim for t in policy_tapes], dtype=np.float64)
        travels = np.array([t.total_travel for t in policy_tapes], dtype=np.float64)
        times = np.array([t.total_time_s for t in policy_tapes], dtype=np.float64)
        rows.append(
            PolicyStats(
                policy_name=policy_name,
                n_episodes=len(policy_tapes),
                mean_final_psnr=float(np.mean(final_psnrs)),
                std_final_psnr=float(np.std(final_psnrs)),
                mean_psnr_auc=float(np.mean(psnr_aucs)),
                std_psnr_auc=float(np.std(psnr_aucs)),
                mean_final_ssim=float(np.mean(final_ssims)),
                mean_total_travel=float(np.mean(travels)),
                mean_time_s=float(np.mean(times)),
            )
        )

    rows.sort(key=lambda r: (r.mean_final_psnr, r.mean_psnr_auc), reverse=True)
    return rows


def format_leaderboard_markdown(
    rows: Sequence[PolicyStats],
    *,
    scene: str = "",
    backend: str = "",
    budget: int | None = None,
) -> str:
    """Format Arena leaderboard rows as a GitHub-flavored Markdown table."""
    header_parts = [p for p in [scene, backend, f"budget={budget}" if budget else ""] if p]
    lines: list[str] = []
    if header_parts:
        lines.append(f"### Viewfinder-GS Arena Leaderboard ({' | '.join(header_parts)})")
        lines.append("")

    lines.append(
        "| Rank | Policy | Final PSNR (dB) | PSNR AUC (dB) | Final SSIM | Travel | Time (s) | Seeds |"
    )
    lines.append(
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for rank, row in enumerate(rows, start=1):
        psnr_str = (
            f"{row.mean_final_psnr:.2f} ± {row.std_final_psnr:.2f}"
            if row.n_episodes > 1
            else f"{row.mean_final_psnr:.2f}"
        )
        auc_str = (
            f"{row.mean_psnr_auc:.2f} ± {row.std_psnr_auc:.2f}"
            if row.n_episodes > 1
            else f"{row.mean_psnr_auc:.2f}"
        )
        lines.append(
            f"| {rank} | `{row.policy_name}` | {psnr_str} | {auc_str} | "
            f"{row.mean_final_ssim:.4f} | {row.mean_total_travel:.2f} | "
            f"{row.mean_time_s:.2f} | {row.n_episodes} |"
        )
    return "\n".join(lines) + "\n"


def format_leaderboard_table(
    rows: Sequence[PolicyStats],
    *,
    scene: str = "",
    backend: str = "",
    budget: int | None = None,
) -> str:
    """Format Arena leaderboard rows as a crisp aligned plain-text CLI table."""
    cols = ["Rank", "Policy", "Final PSNR", "PSNR AUC", "SSIM", "Travel", "Time(s)", "Seeds"]
    table_rows: list[list[str]] = []
    for rank, row in enumerate(rows, start=1):
        psnr_str = (
            f"{row.mean_final_psnr:.2f}±{row.std_final_psnr:.2f}"
            if row.n_episodes > 1
            else f"{row.mean_final_psnr:.2f}"
        )
        auc_str = (
            f"{row.mean_psnr_auc:.2f}±{row.std_psnr_auc:.2f}"
            if row.n_episodes > 1
            else f"{row.mean_psnr_auc:.2f}"
        )
        table_rows.append(
            [
                str(rank),
                row.policy_name,
                psnr_str,
                auc_str,
                f"{row.mean_final_ssim:.4f}",
                f"{row.mean_total_travel:.2f}",
                f"{row.mean_time_s:.2f}",
                str(row.n_episodes),
            ]
        )

    widths = [
        max(len(cols[i]), *(len(r[i]) for r in table_rows)) if table_rows else len(cols[i])
        for i in range(len(cols))
    ]
    align_right = {0, 2, 3, 4, 5, 6, 7}

    def fmt_row(vals: list[str]) -> str:
        cells = [
            val.rjust(widths[i]) if i in align_right else val.ljust(widths[i])
            for i, val in enumerate(vals)
        ]
        return " | ".join(cells)

    sep = "-+-".join("-" * w for w in widths)
    title_parts = [p for p in [scene, backend, f"budget={budget}" if budget else ""] if p]
    lines: list[str] = []
    if title_parts:
        lines.append(f"Viewfinder-GS Arena ({' | '.join(title_parts)})")
    lines.append(fmt_row(cols))
    lines.append(sep)
    for r in table_rows:
        lines.append(fmt_row(r))
    return "\n".join(lines)


def run_episode(
    env: ViewfinderEnv,
    policy: BasePolicy,
    *,
    seed: int,
    policy_name: str | None = None,
    render_milestones: Sequence[int] | None = None,
    eval_cam_idx: int | None = None,
    strip_path: str | Path | None = None,
) -> tuple[EpisodeTape, Path | None]:
    """Run one fixed-seed episode and return its `EpisodeTape` and optional strip PNG path."""
    resolved_name = policy_name or getattr(policy, "name", policy.__class__.__name__)
    policy.reset(seed=seed)
    obs, info = env.reset(seed=seed)

    scene = env.scene
    cam_idx0 = int(info["chosen_cam_idx"])
    pos0 = scene.camera_centers[cam_idx0].tolist()

    tape = EpisodeTape(
        scene=scene.name,
        backend=env.backend,
        policy_name=resolved_name,
        seed=int(seed),
        budget=int(env.budget),
        metadata={
            "scene_dir": str(scene.scene_dir),
            "steps_per_view": int(env.steps_per_view),
            "initial_views": int(env.initial_views),
            "downsample": int(scene.downsample),
            "holdout_stride": int(scene.holdout_stride),
            "eval_indices": [int(i) for i in scene.eval_indices],
        },
    )
    tape.append(
        StepRecord(
            step=0,
            chosen_cam_idx=cam_idx0,
            camera_pos=[float(v) for v in pos0],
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

    milestone_set: set[int] = set()
    chosen_eval_cam: int | None = None
    rendered_frames: list[tuple[int, float, np.ndarray]] = []
    if strip_path is not None and len(scene.eval_indices) > 0:
        milestone_set = set(
            render_milestones if render_milestones is not None else default_milestones(env.budget)
        )
        chosen_eval_cam = int(scene.eval_indices[0] if eval_cam_idx is None else eval_cam_idx)

    terminated = False
    truncated = False
    while not (terminated or truncated):
        mask = env.action_masks()
        action = int(policy.select_action(obs, mask))
        obs, reward, terminated, truncated, info = env.step(action)

        step_num = int(info["step"])
        cam_idx = int(info["chosen_cam_idx"])
        cam_pos = scene.camera_centers[cam_idx].tolist()
        tape.append(
            StepRecord(
                step=step_num,
                chosen_cam_idx=cam_idx,
                camera_pos=[float(v) for v in cam_pos],
                psnr=float(info["psnr"]),
                ssim=float(info["ssim"]),
                delta_psnr=float(info["delta_psnr"]),
                travel_dist=float(info["travel_dist"]),
                n_gaussians=int(info["n_gaussians"]),
                step_time_s=float(info["step_time_s"]),
                action_idx=int(action),
                reward=float(reward),
            )
        )

        if chosen_eval_cam is not None and step_num in milestone_set:
            frame = env.trainer.render_view(chosen_eval_cam)
            rendered_frames.append((step_num, float(info["psnr"]), frame))

    tape.finalize()

    saved_strip: Path | None = None
    if strip_path is not None and rendered_frames and chosen_eval_cam is not None:
        gt_img = scene.get_target_srgb(chosen_eval_cam) if scene.targets_srgb else None
        saved_strip = render_progress_strip(
            rendered_frames,
            strip_path,
            gt_image=gt_img,
            title=f"{scene.name} | {resolved_name} | seed={seed} | eval_cam={chosen_eval_cam}",
        )

    return tape, saved_strip


def run_arena(
    scene_path: str | Path | None = None,
    *,
    policies: Sequence[str | BasePolicy] = ("random", "farthest", "coverage"),
    budget: int = 15,
    seeds: Sequence[int] = (0,),
    backend: Literal["mock", "perf-gs"] = "mock",
    out_dir: str | Path | None = None,
    steps_per_view: int = 40,
    init_steps: int | None = None,
    downsample: int = 4,
    holdout_stride: int = 8,
    max_splats: int = 250_000,
    travel_cost_weight: float = 0.0,
    init_mode: str = "colmap",
    sh_degree: int = 0,
    eval_subsample: int | None = None,
    include_recon_features: bool = False,
    save_strips: bool = True,
    render_milestones: Sequence[int] | None = None,
    scene: SceneBundle | None = None,
    trainer: GSTrainer | None = None,
    trainer_kwargs: dict[str, Any] | None = None,
) -> ArenaResult:
    """Run fixed-seed, fixed-budget evaluations across policies, reusing one scene & trainer."""
    if scene is None and trainer is not None:
        scene = trainer.scene
    if scene is None:
        if scene_path is None:
            raise ValueError("Provide either `scene_path`, `scene`, or `trainer`.")
        scene = SceneBundle.load(
            scene_path,
            downsample=downsample,
            holdout_stride=holdout_stride,
        )

    owns_trainer = trainer is None
    if trainer is None:
        extra = dict(trainer_kwargs or {})
        if eval_subsample is not None and "eval_subsample" not in extra:
            extra["eval_subsample"] = eval_subsample
        if backend == "mock":
            trainer = MockGSTrainer(scene, max_splats=max_splats, **extra)
        elif backend == "perf-gs":
            extra.setdefault("init_mode", init_mode)
            extra.setdefault("sh_degree", sh_degree)
            trainer = IncrementalGSTrainer(scene, max_splats=max_splats, **extra)
        else:
            raise ValueError(f"Unknown backend {backend!r}. Expected 'mock' or 'perf-gs'.")

    out_path = Path(out_dir) if out_dir is not None else None
    tapes: list[EpisodeTape] = []
    tape_paths: list[Path] = []
    strip_paths: list[Path] = []
    seed_list = [int(s) for s in seeds]

    env = ViewfinderEnv(
        scene=scene,
        trainer=trainer,
        backend=backend,
        budget=budget,
        steps_per_view=steps_per_view,
        init_steps=init_steps,
        travel_cost_weight=travel_cost_weight,
        max_splats=max_splats,
        include_recon_features=include_recon_features,
    )

    try:
        for policy_entry in policies:
            if isinstance(policy_entry, str):
                policy_obj = make_policy(policy_entry, seed=seed_list[0] if seed_list else 0)
                policy_label = getattr(policy_obj, "name", policy_entry)
            else:
                policy_obj = policy_entry
                policy_label = getattr(policy_obj, "name", policy_obj.__class__.__name__)

            slug = _slugify(policy_label)
            for seed in seed_list:
                strip_dest = (
                    (out_path / "strips" / f"{slug}_seed{seed}.png")
                    if (out_path is not None and save_strips)
                    else None
                )
                tape, saved_strip = run_episode(
                    env,
                    policy_obj,
                    seed=seed,
                    policy_name=policy_label,
                    render_milestones=render_milestones,
                    strip_path=strip_dest,
                )
                tapes.append(tape)
                if out_path is not None:
                    tape_dest = out_path / "tapes" / f"{slug}_seed{seed}.json"
                    tape.save(tape_dest)
                    tape_paths.append(tape_dest)
                if saved_strip is not None:
                    strip_paths.append(saved_strip)
    finally:
        env.close()
        if owns_trainer:
            trainer.close()

    rows = aggregate_leaderboard(tapes)
    md = format_leaderboard_markdown(rows, scene=scene.name, backend=backend, budget=budget)
    txt = format_leaderboard_table(rows, scene=scene.name, backend=backend, budget=budget)

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "leaderboard.md").write_text(md, encoding="utf-8")
        (out_path / "leaderboard.json").write_text(
            json.dumps(
                {
                    "scene": scene.name,
                    "backend": backend,
                    "budget": int(budget),
                    "seeds": seed_list,
                    "leaderboard": [r.to_dict() for r in rows],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return ArenaResult(
        scene=scene.name,
        backend=backend,
        budget=int(budget),
        seeds=seed_list,
        tapes=tapes,
        tape_paths=tape_paths,
        strip_paths=strip_paths,
        leaderboard_rows=rows,
        leaderboard_markdown=md,
        leaderboard_text=txt,
    )
