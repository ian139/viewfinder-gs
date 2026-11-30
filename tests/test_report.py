"""Unit tests for statistical analysis and visual diagnostics in arena/report.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from viewfinder_gs.arena import (
    EpisodeTape,
    StepRecord,
    bootstrap_summary,
    compare_policies_paired,
    composite_episode_score,
    format_paired_comparison_markdown,
    format_statistical_table_markdown,
    plot_pareto_frontier,
    plot_progression_curves,
    plot_psnr_ssim_curves,
    render_policy_comparison_strip,
    summarize_policies,
)


def _make_tape(
    policy_name: str,
    seed: int,
    *,
    scene: str = "truck",
    psnr_start: float = 12.0,
    psnr_end: float = 20.0,
    ssim_start: float = 0.45,
    ssim_end: float = 0.78,
    travel_per_step: float = 1.0,
    budget: int = 5,
) -> EpisodeTape:
    tape = EpisodeTape(
        scene=scene,
        backend="mock",
        policy_name=policy_name,
        seed=seed,
        budget=budget,
    )
    psnrs = np.linspace(psnr_start, psnr_end, budget + 1)
    ssims = np.linspace(ssim_start, ssim_end, budget + 1)
    for step in range(budget + 1):
        delta = 0.0 if step == 0 else float(psnrs[step] - psnrs[step - 1])
        travel = 0.0 if step == 0 else float(travel_per_step)
        tape.append(
            StepRecord(
                step=step,
                chosen_cam_idx=step,
                camera_pos=[float(step), 0.0, 0.0],
                psnr=float(psnrs[step]),
                ssim=float(ssims[step]),
                delta_psnr=delta,
                travel_dist=travel,
                n_gaussians=10_000 + 500 * step,
                step_time_s=0.1,
                action_idx=step,
                reward=delta,
            )
        )
    tape.finalize()
    return tape


def _synthetic_tapes() -> list[EpisodeTape]:
    tapes: list[EpisodeTape] = []
    for seed in range(5):
        offset = 0.25 * (seed - 2)
        tapes.append(
            _make_tape(
                "attention_ppo",
                seed,
                psnr_end=21.2 + offset,
                ssim_end=0.81 + 0.005 * seed,
                travel_per_step=0.65,
            )
        )
        tapes.append(
            _make_tape(
                "coverage",
                seed,
                psnr_end=20.6 + offset,
                ssim_end=0.79 + 0.005 * seed,
                travel_per_step=1.15,
            )
        )
        tapes.append(
            _make_tape(
                "random",
                seed,
                psnr_end=18.9 + offset,
                ssim_end=0.72 + 0.005 * seed,
                travel_per_step=1.40,
            )
        )
    return tapes


def test_bootstrap_summary_basic_and_deterministic() -> None:
    vals = [18.0, 19.0, 20.0, 21.0, 22.0]
    m1 = bootstrap_summary(vals, n_resamples=1000, seed=123)
    m2 = bootstrap_summary(vals, n_resamples=1000, seed=123)

    assert m1 == m2
    assert m1.n == 5
    assert m1.mean == pytest.approx(20.0)
    assert m1.median == pytest.approx(20.0)
    assert m1.std == pytest.approx(np.std(vals, ddof=1))
    assert m1.ci_low < m1.mean < m1.ci_high
    assert m1.ci_low >= min(vals)
    assert m1.ci_high <= max(vals)

    single = bootstrap_summary([19.5])
    assert single.n == 1
    assert single.mean == 19.5
    assert single.std == 0.0
    assert single.ci_low == 19.5
    assert single.ci_high == 19.5

    empty = bootstrap_summary([])
    assert empty.n == 0
    assert empty.mean == 0.0


def test_summarize_policies_and_composite_score() -> None:
    tapes = _synthetic_tapes()
    summaries = summarize_policies(tapes, travel_cost_weight=0.25, n_resamples=500, seed=7)
    assert [s.policy_name for s in summaries] == ["attention_ppo", "coverage", "random"]

    attn = summaries[0]
    assert attn.n_episodes == 5
    assert attn.final_psnr.mean == pytest.approx(21.2, abs=1e-6)
    assert attn.total_travel.mean == pytest.approx(5 * 0.65, abs=1e-6)
    expected_comp = 21.2 - 0.25 * (5 * 0.65)
    assert attn.composite_score.mean == pytest.approx(expected_comp, abs=1e-6)
    assert composite_episode_score(tapes[0], travel_cost_weight=0.25) == pytest.approx(
        tapes[0].final_psnr - 0.25 * tapes[0].total_travel
    )

    md_plain = format_statistical_table_markdown(summaries, show_composite=False)
    assert "attention_ppo" in md_plain
    assert "95% CI" in md_plain

    md_comp = format_statistical_table_markdown(summaries, show_composite=True)
    assert "Score (PSNR - λ·Travel)" in md_comp


def test_paired_comparison_matches_scene_and_seed() -> None:
    tapes = _synthetic_tapes()
    cmp_psnr = compare_policies_paired(
        tapes,
        policy_name="attention_ppo",
        baseline_name="random",
        metric="final_psnr",
        n_resamples=500,
        seed=11,
    )
    assert cmp_psnr.n_pairs == 5
    assert cmp_psnr.mean_delta == pytest.approx(2.3, abs=1e-6)
    assert cmp_psnr.wins == 5
    assert cmp_psnr.losses == 0
    assert cmp_psnr.win_rate == pytest.approx(1.0)
    assert cmp_psnr.ci_low > 0.0

    cmp_travel = compare_policies_paired(
        tapes,
        policy_name="attention_ppo",
        baseline_name="coverage",
        metric="total_travel",
        higher_is_better=False,
        n_resamples=500,
        seed=11,
    )
    assert cmp_travel.n_pairs == 5
    assert cmp_travel.mean_delta < 0.0
    assert cmp_travel.wins == 5
    assert cmp_travel.win_rate == pytest.approx(1.0)

    md = format_paired_comparison_markdown([cmp_psnr, cmp_travel])
    assert "`attention_ppo` vs `random`" in md
    assert "5/5 (100%)" in md


def test_plot_progression_and_psnr_ssim_curves(tmp_path: Path) -> None:
    tapes = _synthetic_tapes()
    out_single = plot_progression_curves(
        tapes,
        tmp_path / "psnr_curve.png",
        metric="psnr",
        title="Truck PSNR Curve",
        band="ci95",
    )
    out_dual = plot_psnr_ssim_curves(
        tapes,
        tmp_path / "psnr_ssim.png",
        title="Truck PSNR & SSIM",
        band="std",
    )

    for path, expected_size in [(out_single, (920, 540)), (out_dual, (1280, 540))]:
        assert path.exists()
        assert path.stat().st_size > 1024
        img = Image.open(path)
        assert img.size == expected_size
        arr = np.asarray(img, dtype=np.float32)
        assert float(arr.std()) > 5.0


def test_plot_pareto_frontier(tmp_path: Path) -> None:
    tapes = _synthetic_tapes()
    out_path = plot_pareto_frontier(
        tapes,
        tmp_path / "pareto.png",
        travel_cost_weight=0.25,
        title="PSNR vs Travel Pareto Frontier",
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 1024
    img = Image.open(out_path)
    assert img.size == (920, 580)
    arr = np.asarray(img, dtype=np.float32)
    assert float(arr.std()) > 5.0


def test_render_policy_comparison_strip_with_error_heatmap(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    h, w = 120, 180
    gt = np.zeros((h, w, 3), dtype=np.float32)
    gt[..., 0] = np.linspace(0.1, 0.9, w)[None, :]
    gt[..., 1] = np.linspace(0.2, 0.8, h)[:, None]
    gt[..., 2] = 0.4

    renders = [
        ("random", np.clip(gt + rng.normal(0.0, 0.14, gt.shape).astype(np.float32), 0.0, 1.0), 17.1),
        ("coverage", np.clip(gt + rng.normal(0.0, 0.06, gt.shape).astype(np.float32), 0.0, 1.0), 21.4),
        ("attention_ppo", np.clip(gt + rng.normal(0.0, 0.03, gt.shape).astype(np.float32), 0.0, 1.0), 23.8),
    ]
    out_path = render_policy_comparison_strip(
        gt,
        renders,
        tmp_path / "comparison_strip.png",
        title="Truck Held-Out View #0",
        error_amplification=4.0,
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 2048
    img = Image.open(out_path)
    # 4 columns (GT + 3 policies), each at least 220px wide
    assert img.width >= 4 * 220
    assert img.height >= 2 * 140
    arr = np.asarray(img, dtype=np.float32)
    assert float(arr.std()) > 10.0
