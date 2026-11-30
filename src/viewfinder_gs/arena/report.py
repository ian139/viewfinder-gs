"""Publication-grade statistical analysis and visual diagnostics for Viewfinder-GS Arena."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from viewfinder_gs.arena.tape import EpisodeTape

# ---------------------------------------------------------------------------
# Colorblind-friendly publication palette (Okabe-Ito inspired)
# ---------------------------------------------------------------------------

_POLICY_COLORS: dict[str, tuple[int, int, int]] = {
    "attention_ppo": (37, 99, 235),  # Royal blue
    "attention": (37, 99, 235),
    "uncertainty": (217, 119, 6),  # Amber
    "coverage": (5, 150, 105),  # Emerald
    "farthest": (124, 58, 237),  # Violet
    "random": (100, 116, 139),  # Slate
}

_FALLBACK_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),
    (8, 145, 178),
    (190, 24, 93),
    (101, 163, 13),
    (234, 88, 12),
    (79, 70, 229),
)

_POLICY_DISPLAY_NAMES: dict[str, str] = {
    "attention_ppo": "AttentionPPO",
    "attention": "AttentionPPO",
    "uncertainty": "Uncertainty",
    "coverage": "Coverage",
    "farthest": "Farthest",
    "random": "Random",
}


def _policy_color(policy_name: str, fallback_idx: int = 0) -> tuple[int, int, int]:
    key = policy_name.lower()
    if key in _POLICY_COLORS:
        return _POLICY_COLORS[key]
    for prefix, color in _POLICY_COLORS.items():
        if key.startswith(prefix):
            return color
    return _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)]


def _display_name(policy_name: str) -> str:
    key = policy_name.lower()
    if key in _POLICY_DISPLAY_NAMES:
        return _POLICY_DISPLAY_NAMES[key]
    for prefix, label in _POLICY_DISPLAY_NAMES.items():
        if key.startswith(prefix):
            return label
    return policy_name


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font with cross-platform fallback."""
    candidates = (
        [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    index = 1 if bold else 0
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=index if path.endswith(".ttc") else 0)
            except OSError:
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Statistical Summaries & Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapMetric:
    """Summary statistics with percentile bootstrap confidence interval."""

    mean: float
    std: float
    median: float
    ci_low: float
    ci_high: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": float(self.mean),
            "std": float(self.std),
            "median": float(self.median),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "n": int(self.n),
        }


def bootstrap_summary(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapMetric:
    """Compute mean, sample std (ddof=1), median, and percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return BootstrapMetric(0.0, 0.0, 0.0, 0.0, 0.0, 0)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    if n == 1:
        return BootstrapMetric(mean_val, 0.0, median_val, mean_val, mean_val, 1)

    std_val = float(np.std(arr, ddof=1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - float(confidence)
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapMetric(
        mean=mean_val,
        std=std_val,
        median=median_val,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n=n,
    )


def effective_episode_travel(tape: EpisodeTape) -> float:
    """Return normalized travel distance if recorded in tape metadata, else raw total_travel."""
    if "total_travel_norm" in tape.metadata:
        return float(tape.metadata["total_travel_norm"])
    extent = tape.metadata.get("scene_extent")
    if extent is not None and float(extent) > 1e-9:
        return float(tape.total_travel) / float(extent)
    return float(tape.total_travel)


def composite_episode_score(tape: EpisodeTape, *, travel_cost_weight: float = 0.0) -> float:
    """Compute travel-penalized episode score: final_psnr - lambda * travel."""
    return float(tape.final_psnr - float(travel_cost_weight) * effective_episode_travel(tape))


def _extract_tape_metric(
    tape: EpisodeTape,
    metric: str,
    *,
    travel_cost_weight: float = 0.0,
) -> float:
    if metric == "final_psnr":
        return float(tape.final_psnr)
    if metric == "psnr_auc":
        return float(tape.psnr_auc)
    if metric == "final_ssim":
        return float(tape.final_ssim)
    if metric == "total_travel":
        return effective_episode_travel(tape)
    if metric == "total_travel_world":
        return float(tape.total_travel)
    if metric == "total_time_s":
        return float(tape.total_time_s)
    if metric == "composite_score":
        return composite_episode_score(tape, travel_cost_weight=travel_cost_weight)
    raise ValueError(
        f"Unknown metric {metric!r}. Expected one of 'final_psnr', 'psnr_auc', "
        "'final_ssim', 'total_travel', 'total_travel_world', 'total_time_s', 'composite_score'."
    )


@dataclass(frozen=True)
class PolicyStatisticalSummary:
    """Comprehensive bootstrap statistical summary for one policy across episodes."""

    policy_name: str
    n_episodes: int
    travel_cost_weight: float
    final_psnr: BootstrapMetric
    psnr_auc: BootstrapMetric
    final_ssim: BootstrapMetric
    total_travel: BootstrapMetric
    composite_score: BootstrapMetric
    total_time_s: BootstrapMetric

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "n_episodes": int(self.n_episodes),
            "travel_cost_weight": float(self.travel_cost_weight),
            "final_psnr": self.final_psnr.to_dict(),
            "psnr_auc": self.psnr_auc.to_dict(),
            "final_ssim": self.final_ssim.to_dict(),
            "total_travel": self.total_travel.to_dict(),
            "composite_score": self.composite_score.to_dict(),
            "total_time_s": self.total_time_s.to_dict(),
        }


def summarize_policies(
    tapes: Sequence[EpisodeTape],
    *,
    travel_cost_weight: float = 0.0,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    sort_by: Literal["composite_score", "final_psnr", "psnr_auc", "final_ssim"] = "composite_score",
) -> list[PolicyStatisticalSummary]:
    """Compute per-policy mean, std, median, and 95% bootstrap CI over EpisodeTapes."""
    grouped: dict[str, list[EpisodeTape]] = defaultdict(list)
    for tape in tapes:
        grouped[tape.policy_name].append(tape)

    summaries: list[PolicyStatisticalSummary] = []
    for idx, (policy_name, policy_tapes) in enumerate(sorted(grouped.items())):
        s_seed = seed + idx * 17
        summaries.append(
            PolicyStatisticalSummary(
                policy_name=policy_name,
                n_episodes=len(policy_tapes),
                travel_cost_weight=float(travel_cost_weight),
                final_psnr=bootstrap_summary(
                    [t.final_psnr for t in policy_tapes],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed,
                ),
                psnr_auc=bootstrap_summary(
                    [t.psnr_auc for t in policy_tapes],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed + 1,
                ),
                final_ssim=bootstrap_summary(
                    [t.final_ssim for t in policy_tapes],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed + 2,
                ),
                total_travel=bootstrap_summary(
                    [effective_episode_travel(t) for t in policy_tapes],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed + 3,
                ),
                composite_score=bootstrap_summary(
                    [
                        composite_episode_score(t, travel_cost_weight=travel_cost_weight)
                        for t in policy_tapes
                    ],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed + 4,
                ),
                total_time_s=bootstrap_summary(
                    [t.total_time_s for t in policy_tapes],
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=s_seed + 5,
                ),
            )
        )

    summaries.sort(
        key=lambda row: (getattr(row, sort_by).mean, row.final_psnr.mean, row.psnr_auc.mean),
        reverse=True,
    )
    return summaries


@dataclass(frozen=True)
class PairedComparison:
    """Paired (same scene & seed) statistical comparison of policy vs. baseline."""

    policy_name: str
    baseline_name: str
    metric: str
    n_pairs: int
    mean_delta: float
    std_delta: float
    median_delta: float
    ci_low: float
    ci_high: float
    wins: int
    ties: int
    losses: int
    win_rate: float
    paired_deltas: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "baseline_name": self.baseline_name,
            "metric": self.metric,
            "n_pairs": int(self.n_pairs),
            "mean_delta": float(self.mean_delta),
            "std_delta": float(self.std_delta),
            "median_delta": float(self.median_delta),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "wins": int(self.wins),
            "ties": int(self.ties),
            "losses": int(self.losses),
            "win_rate": float(self.win_rate),
            "paired_deltas": [float(d) for d in self.paired_deltas],
        }


def compare_policies_paired(
    tapes: Sequence[EpisodeTape],
    *,
    policy_name: str,
    baseline_name: str,
    metric: str = "final_psnr",
    travel_cost_weight: float = 0.0,
    higher_is_better: bool = True,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> PairedComparison:
    """Compare two policies paired by identical `(scene, seed)` episodes."""
    by_policy: dict[str, dict[tuple[str, int], EpisodeTape]] = defaultdict(dict)
    for tape in tapes:
        if tape.policy_name in (policy_name, baseline_name):
            by_policy[tape.policy_name][(tape.scene, int(tape.seed))] = tape

    policy_map = by_policy.get(policy_name, {})
    baseline_map = by_policy.get(baseline_name, {})
    shared_keys = sorted(set(policy_map.keys()) & set(baseline_map.keys()))

    deltas: list[float] = []
    wins = 0
    ties = 0
    losses = 0
    eps = 1e-9

    for key in shared_keys:
        val_p = _extract_tape_metric(
            policy_map[key], metric, travel_cost_weight=travel_cost_weight
        )
        val_b = _extract_tape_metric(
            baseline_map[key], metric, travel_cost_weight=travel_cost_weight
        )
        delta = val_p - val_b
        deltas.append(delta)
        signed = delta if higher_is_better else -delta
        if signed > eps:
            wins += 1
        elif signed < -eps:
            losses += 1
        else:
            ties += 1

    boot = bootstrap_summary(
        deltas,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    n_pairs = len(deltas)
    win_rate = float(wins / n_pairs) if n_pairs > 0 else 0.0
    return PairedComparison(
        policy_name=policy_name,
        baseline_name=baseline_name,
        metric=metric,
        n_pairs=n_pairs,
        mean_delta=boot.mean,
        std_delta=boot.std,
        median_delta=boot.median,
        ci_low=boot.ci_low,
        ci_high=boot.ci_high,
        wins=wins,
        ties=ties,
        losses=losses,
        win_rate=win_rate,
        paired_deltas=tuple(deltas),
    )


def format_statistical_table_markdown(
    summaries: Sequence[PolicyStatisticalSummary],
    *,
    show_composite: bool = False,
) -> str:
    """Render per-policy bootstrap statistics as a publication-grade Markdown table."""
    if show_composite:
        header = (
            "| Policy | Final PSNR (dB) | 95% CI | PSNR AUC (dB) | Final SSIM | "
            "Travel | Score (PSNR - λ·Travel) | Score 95% CI |"
        )
        align = "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |"
    else:
        header = (
            "| Policy | Final PSNR (dB) | 95% CI | PSNR AUC (dB) | Final SSIM | "
            "Travel | Seeds |"
        )
        align = "| :--- | ---: | :---: | ---: | ---: | ---: | ---: |"

    lines = [header, align]
    for s in summaries:
        psnr_str = f"{s.final_psnr.mean:.2f} ± {s.final_psnr.std:.2f}"
        ci_str = f"[{s.final_psnr.ci_low:.2f}, {s.final_psnr.ci_high:.2f}]"
        auc_str = f"{s.psnr_auc.mean:.2f} ± {s.psnr_auc.std:.2f}"
        ssim_str = f"{s.final_ssim.mean:.4f} ± {s.final_ssim.std:.4f}"
        travel_str = f"{s.total_travel.mean:.2f} ± {s.total_travel.std:.2f}"
        if show_composite:
            comp_str = f"{s.composite_score.mean:.2f} ± {s.composite_score.std:.2f}"
            comp_ci = f"[{s.composite_score.ci_low:.2f}, {s.composite_score.ci_high:.2f}]"
            lines.append(
                f"| `{s.policy_name}` | {psnr_str} | {ci_str} | {auc_str} | "
                f"{ssim_str} | {travel_str} | {comp_str} | {comp_ci} |"
            )
        else:
            lines.append(
                f"| `{s.policy_name}` | {psnr_str} | {ci_str} | {auc_str} | "
                f"{ssim_str} | {travel_str} | {s.n_episodes} |"
            )
    return "\n".join(lines) + "\n"


def format_paired_comparison_markdown(comparisons: Sequence[PairedComparison]) -> str:
    """Render paired comparison results vs. baselines as a Markdown table."""
    lines = [
        "| Comparison | Metric | Mean Δ | 95% Bootstrap CI | Win Rate |",
        "| :--- | :--- | ---: | :---: | ---: |",
    ]
    for c in comparisons:
        sign = "+" if c.mean_delta >= 0 else ""
        ci_str = f"[{c.ci_low:+.2f}, {c.ci_high:+.2f}]"
        win_str = f"{c.wins}/{c.n_pairs} ({100.0 * c.win_rate:.0f}%)"
        lines.append(
            f"| `{c.policy_name}` vs `{c.baseline_name}` | `{c.metric}` | "
            f"{sign}{c.mean_delta:.2f} | {ci_str} | {win_str} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Internal Drawing Helpers (2x Supersampled Anti-Aliased Pillow Plotting)
# ---------------------------------------------------------------------------


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return [0.0, 1.0]
    if abs(vmax - vmin) < 1e-9:
        return [vmin - 0.5, vmin, vmin + 0.5]
    raw_step = (vmax - vmin) / max(1, count - 1)
    mag = 10.0 ** np.floor(np.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        step = 1.0 * mag
    elif norm <= 3.0:
        step = 2.0 * mag
    elif norm <= 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = np.floor(vmin / step) * step
    end = np.ceil(vmax / step) * step
    ticks = np.arange(start, end + 0.5 * step, step)
    return [float(t) for t in ticks]


def _draw_curve_panel(
    canvas: Image.Image,
    *,
    box: tuple[int, int, int, int],
    tapes: Sequence[EpisodeTape],
    metric: Literal["psnr", "ssim"],
    policy_names: Sequence[str],
    band: Literal["ci95", "std"] = "ci95",
    panel_title: str = "",
    scale: int = 2,
) -> None:
    """Draw a single progression curve panel onto an RGBA supersampled canvas."""
    x0, y0, x1, y1 = box
    ml = 68 * scale
    mr = 22 * scale
    mt = 42 * scale
    mb = 50 * scale
    px0, py0 = x0 + ml, y0 + mt
    px1, py1 = x1 - mr, y1 - mb
    pw = max(1, px1 - px0)
    ph = max(1, py1 - py0)

    # Group step series per policy
    grouped: dict[str, list[EpisodeTape]] = defaultdict(list)
    for tape in tapes:
        grouped[tape.policy_name].append(tape)

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    all_steps: list[int] = []
    all_lo: list[float] = []
    all_hi: list[float] = []

    for pname in policy_names:
        ptapes = grouped.get(pname, [])
        if not ptapes:
            continue
        by_step: dict[int, list[float]] = defaultdict(list)
        for t in ptapes:
            for rec in t.steps:
                val = float(rec.psnr) if metric == "psnr" else float(rec.ssim)
                by_step[int(rec.step)].append(val)
        steps_sorted = sorted(by_step.keys())
        if not steps_sorted:
            continue
        means = []
        lows = []
        highs = []
        for st in steps_sorted:
            vals = by_step[st]
            arr = np.asarray(vals, dtype=np.float64)
            m = float(np.mean(arr))
            if band == "ci95" and len(vals) > 1:
                bm = bootstrap_summary(vals, n_resamples=1000, seed=100 + st)
                lo, hi = bm.ci_low, bm.ci_high
            else:
                sd = float(np.std(arr, ddof=1)) if len(vals) > 1 else 0.0
                lo, hi = m - sd, m + sd
            means.append(m)
            lows.append(lo)
            highs.append(hi)
        s_arr = np.asarray(steps_sorted, dtype=np.float64)
        m_arr = np.asarray(means, dtype=np.float64)
        lo_arr = np.asarray(lows, dtype=np.float64)
        hi_arr = np.asarray(highs, dtype=np.float64)
        series[pname] = (s_arr, m_arr, lo_arr, hi_arr)
        all_steps.extend(steps_sorted)
        all_lo.extend(lows)
        all_hi.extend(highs)

    if not all_steps:
        return

    xmin = float(min(all_steps))
    xmax = float(max(all_steps))
    if xmax <= xmin:
        xmax = xmin + 1.0

    ymin_raw = float(min(all_lo))
    ymax_raw = float(max(all_hi))
    pad_y = max(0.02 if metric == "ssim" else 0.4, 0.08 * (ymax_raw - ymin_raw))
    yticks = _nice_ticks(ymin_raw - pad_y, ymax_raw + pad_y, count=5)
    ymin = yticks[0]
    ymax = yticks[-1]
    if ymax <= ymin:
        ymax = ymin + 1.0

    def tx(x: float) -> float:
        return px0 + ((x - xmin) / (xmax - xmin)) * pw

    def ty(y: float) -> float:
        return py1 - ((y - ymin) / (ymax - ymin)) * ph

    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(15 * scale, bold=True)
    font_axis = _load_font(12 * scale, bold=True)
    font_tick = _load_font(11 * scale)

    # Plot background
    draw.rectangle([px0, py0, px1, py1], fill=(248, 250, 252, 255))

    # Horizontal gridlines & Y ticks
    for yt in yticks:
        yy = round(ty(yt))
        if py0 <= yy <= py1:
            draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240, 255), width=scale)
            label = f"{yt:.2f}" if metric == "ssim" else f"{yt:.1f}"
            bbox = draw.textbbox((0, 0), label, font=font_tick)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((px0 - 8 * scale - tw, yy - th // 2), label, fill=(71, 85, 105, 255), font=font_tick)

    # Vertical gridlines & X ticks
    step_span = round(xmax - xmin)
    x_step = 1 if step_span <= 6 else (2 if step_span <= 12 else 3 if step_span <= 18 else 5)
    xticks = list(range(int(xmin), int(xmax) + 1, x_step))
    if int(xmax) not in xticks:
        xticks.append(int(xmax))
    for xt in xticks:
        xx = round(tx(float(xt)))
        draw.line([(xx, py0), (xx, py1)], fill=(236, 240, 246, 255), width=scale)
        label = str(xt)
        bbox = draw.textbbox((0, 0), label, font=font_tick)
        tw = bbox[2] - bbox[0]
        draw.text((xx - tw // 2, py1 + 8 * scale), label, fill=(71, 85, 105, 255), font=font_tick)

    # Shaded confidence / std bands first (alpha composited)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for idx, pname in enumerate(policy_names):
        if pname not in series:
            continue
        s_arr, _m_arr, lo_arr, hi_arr = series[pname]
        if len(s_arr) < 2:
            continue
        color = _policy_color(pname, idx)
        upper = [(tx(float(x)), ty(float(y))) for x, y in zip(s_arr, hi_arr)]
        lower = [(tx(float(x)), ty(float(y))) for x, y in zip(s_arr[::-1], lo_arr[::-1])]
        odraw.polygon(upper + lower, fill=(*color, 44))
    canvas.alpha_composite(overlay)
    draw = ImageDraw.Draw(canvas)

    # Mean curves + markers
    for idx, pname in enumerate(policy_names):
        if pname not in series:
            continue
        s_arr, m_arr, _lo_arr, _hi_arr = series[pname]
        color = _policy_color(pname, idx)
        pts = [(tx(float(x)), ty(float(y))) for x, y in zip(s_arr, m_arr)]
        line_w = int(2.8 * scale) if pname.lower().startswith("attention") else int(2.2 * scale)
        if len(pts) >= 2:
            draw.line(pts, fill=(*color, 255), width=line_w, joint="curve")
        r = int(3.2 * scale)
        for px, py in pts:
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(*color, 255), outline=(255, 255, 255, 255), width=scale)

    # Axes border
    draw.rectangle([px0, py0, px1, py1], outline=(51, 65, 85, 255), width=int(1.5 * scale))

    # Panel title & axis labels
    if panel_title:
        bbox = draw.textbbox((0, 0), panel_title, font=font_title)
        tw = bbox[2] - bbox[0]
        draw.text(((px0 + px1 - tw) // 2, y0 + 12 * scale), panel_title, fill=(15, 23, 42, 255), font=font_title)

    xlabel = "Captured Views (Step)"
    xbbox = draw.textbbox((0, 0), xlabel, font=font_axis)
    draw.text(((px0 + px1 - (xbbox[2] - xbbox[0])) // 2, py1 + 28 * scale), xlabel, fill=(30, 41, 59, 255), font=font_axis)

    ylabel = "Held-Out PSNR (dB)" if metric == "psnr" else "Held-Out SSIM"
    # Render rotated Y label onto a temporary image
    ybbox = draw.textbbox((0, 0), ylabel, font=font_axis)
    yw, yh = ybbox[2] - ybbox[0] + 8, ybbox[3] - ybbox[1] + 8
    y_img = Image.new("RGBA", (yw, yh), (0, 0, 0, 0))
    ImageDraw.Draw(y_img).text((4, 2), ylabel, fill=(30, 41, 59, 255), font=font_axis)
    y_rot = y_img.rotate(90, expand=True)
    canvas.alpha_composite(y_rot, (x0 + 10 * scale, (py0 + py1 - y_rot.height) // 2))


def _draw_legend_bar(
    canvas: Image.Image,
    *,
    policy_names: Sequence[str],
    y_top: int,
    scale: int = 2,
) -> None:
    draw = ImageDraw.Draw(canvas)
    font = _load_font(12 * scale, bold=True)
    items: list[tuple[str, tuple[int, int, int], int]] = []
    swatch_w = 22 * scale
    gap_item = 24 * scale
    gap_text = 8 * scale

    for idx, pname in enumerate(policy_names):
        label = _display_name(pname)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        items.append((label, _policy_color(pname, idx), swatch_w + gap_text + tw))

    total_w = sum(w for _, _, w in items) + gap_item * max(0, len(items) - 1)
    x = max(20 * scale, (canvas.width - total_w) // 2)
    cy = y_top + 12 * scale
    for label, color, item_w in items:
        draw.line([(x, cy), (x + swatch_w, cy)], fill=(*color, 255), width=3 * scale)
        r = 4 * scale
        mx = x + swatch_w // 2
        draw.ellipse([mx - r, cy - r, mx + r, cy + r], fill=(*color, 255), outline=(255, 255, 255, 255), width=scale)
        draw.text((x + swatch_w + gap_text, y_top + 4 * scale), label, fill=(30, 41, 59, 255), font=font)
        x += item_w + gap_item


# ---------------------------------------------------------------------------
# Public Figure Generators
# ---------------------------------------------------------------------------


def _resolve_policy_order(
    tapes: Sequence[EpisodeTape],
    policy_order: Sequence[str] | None,
) -> list[str]:
    present = list(dict.fromkeys(t.policy_name for t in tapes))
    if policy_order is None:
        preferred = ["attention_ppo", "uncertainty", "coverage", "farthest", "random"]
        ordered = [p for p in preferred if p in present]
        ordered.extend(p for p in present if p not in ordered)
        return ordered
    ordered = [p for p in policy_order if p in present]
    ordered.extend(p for p in present if p not in ordered)
    return ordered


def plot_progression_curves(
    tapes: Sequence[EpisodeTape],
    out_path: str | Path,
    *,
    metric: Literal["psnr", "ssim"] = "psnr",
    title: str = "",
    band: Literal["ci95", "std"] = "ci95",
    width: int = 920,
    height: int = 540,
    policy_order: Sequence[str] | None = None,
) -> Path:
    """Plot a single PSNR or SSIM progression curve across episode steps with shaded bands."""
    if not tapes:
        raise ValueError("Cannot plot progression curves with zero tapes.")

    scale = 2
    canvas = Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    policy_names = _resolve_policy_order(tapes, policy_order)

    top_offset = 0
    if title:
        font_main = _load_font(17 * scale, bold=True)
        bbox = draw.textbbox((0, 0), title, font=font_main)
        tw = bbox[2] - bbox[0]
        draw.text(((canvas.width - tw) // 2, 14 * scale), title, fill=(15, 23, 42, 255), font=font_main)
        top_offset = 36 * scale

    legend_h = 34 * scale
    _draw_legend_bar(canvas, policy_names=policy_names, y_top=top_offset + 4 * scale, scale=scale)

    band_label = "95% Bootstrap CI" if band == "ci95" else "±1 SD"
    subtitle = f"{metric.upper()} Progression (mean, shaded {band_label})"
    _draw_curve_panel(
        canvas,
        box=(12 * scale, top_offset + legend_h, canvas.width - 12 * scale, canvas.height - 10 * scale),
        tapes=tapes,
        metric=metric,
        policy_names=policy_names,
        band=band,
        panel_title=subtitle,
        scale=scale,
    )

    final_img = canvas.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(dest, format="PNG")
    return dest


def plot_psnr_ssim_curves(
    tapes: Sequence[EpisodeTape],
    out_path: str | Path,
    *,
    title: str = "",
    band: Literal["ci95", "std"] = "ci95",
    width: int = 1280,
    height: int = 540,
    policy_order: Sequence[str] | None = None,
) -> Path:
    """Plot side-by-side PSNR & SSIM progression curves with shaded uncertainty bands."""
    if not tapes:
        raise ValueError("Cannot plot PSNR/SSIM curves with zero tapes.")

    scale = 2
    canvas = Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    policy_names = _resolve_policy_order(tapes, policy_order)

    top_offset = 0
    if title:
        font_main = _load_font(18 * scale, bold=True)
        bbox = draw.textbbox((0, 0), title, font=font_main)
        tw = bbox[2] - bbox[0]
        draw.text(((canvas.width - tw) // 2, 14 * scale), title, fill=(15, 23, 42, 255), font=font_main)
        top_offset = 38 * scale

    legend_h = 34 * scale
    _draw_legend_bar(canvas, policy_names=policy_names, y_top=top_offset + 4 * scale, scale=scale)

    mid_x = canvas.width // 2
    band_label = "95% CI" if band == "ci95" else "±1 SD"
    panel_top = top_offset + legend_h
    panel_bottom = canvas.height - 10 * scale

    _draw_curve_panel(
        canvas,
        box=(12 * scale, panel_top, mid_x - 6 * scale, panel_bottom),
        tapes=tapes,
        metric="psnr",
        policy_names=policy_names,
        band=band,
        panel_title=f"Held-Out PSNR (mean & {band_label})",
        scale=scale,
    )
    _draw_curve_panel(
        canvas,
        box=(mid_x + 6 * scale, panel_top, canvas.width - 12 * scale, panel_bottom),
        tapes=tapes,
        metric="ssim",
        policy_names=policy_names,
        band=band,
        panel_title=f"Held-Out SSIM (mean & {band_label})",
        scale=scale,
    )

    final_img = canvas.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(dest, format="PNG")
    return dest


def plot_pareto_frontier(
    tapes: Sequence[EpisodeTape],
    out_path: str | Path,
    *,
    travel_cost_weight: float = 0.0,
    title: str = "",
    width: int = 920,
    height: int = 580,
    policy_order: Sequence[str] | None = None,
) -> Path:
    """Plot Final PSNR vs. Total Camera Travel Distance with Pareto-optimal frontier."""
    if not tapes:
        raise ValueError("Cannot plot Pareto frontier with zero tapes.")

    scale = 2
    canvas = Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    policy_names = _resolve_policy_order(tapes, policy_order)

    grouped: dict[str, list[EpisodeTape]] = defaultdict(list)
    for t in tapes:
        grouped[t.policy_name].append(t)

    top_offset = 0
    if title:
        font_main = _load_font(17 * scale, bold=True)
        bbox = draw.textbbox((0, 0), title, font=font_main)
        draw.text(((canvas.width - (bbox[2] - bbox[0])) // 2, 14 * scale), title, fill=(15, 23, 42, 255), font=font_main)
        top_offset = 36 * scale

    legend_h = 34 * scale
    _draw_legend_bar(canvas, policy_names=policy_names, y_top=top_offset + 4 * scale, scale=scale)

    px0 = 86 * scale
    py0 = top_offset + legend_h + 20 * scale
    px1 = canvas.width - 36 * scale
    py1 = canvas.height - 64 * scale
    pw = max(1, px1 - px0)
    ph = max(1, py1 - py0)

    all_x = [effective_episode_travel(t) for t in tapes]
    all_y = [float(t.final_psnr) for t in tapes]
    x_pad = max(0.3, 0.12 * (max(all_x) - min(all_x)))
    y_pad = max(0.3, 0.12 * (max(all_y) - min(all_y)))
    xticks = _nice_ticks(max(0.0, min(all_x) - x_pad), max(all_x) + x_pad, count=6)
    yticks = _nice_ticks(min(all_y) - y_pad, max(all_y) + y_pad, count=5)
    xmin, xmax = xticks[0], xticks[-1]
    ymin, ymax = yticks[0], yticks[-1]
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def tx(x: float) -> float:
        return px0 + ((x - xmin) / (xmax - xmin)) * pw

    def ty(y: float) -> float:
        return py1 - ((y - ymin) / (ymax - ymin)) * ph

    font_axis = _load_font(13 * scale, bold=True)
    font_tick = _load_font(11 * scale)
    font_annot = _load_font(11 * scale, bold=True)

    draw.rectangle([px0, py0, px1, py1], fill=(248, 250, 252, 255))

    # Gridlines
    for yt in yticks:
        yy = round(ty(yt))
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240, 255), width=scale)
        lbl = f"{yt:.1f}"
        bbox = draw.textbbox((0, 0), lbl, font=font_tick)
        draw.text((px0 - 8 * scale - (bbox[2] - bbox[0]), yy - (bbox[3] - bbox[1]) // 2), lbl, fill=(71, 85, 105, 255), font=font_tick)

    for xt in xticks:
        xx = round(tx(xt))
        draw.line([(xx, py0), (xx, py1)], fill=(226, 232, 240, 255), width=scale)
        lbl = f"{xt:.1f}"
        bbox = draw.textbbox((0, 0), lbl, font=font_tick)
        draw.text((xx - (bbox[2] - bbox[0]) // 2, py1 + 8 * scale), lbl, fill=(71, 85, 105, 255), font=font_tick)

    # Optional iso-return contours: PSNR - lambda * travel = const
    if travel_cost_weight > 0.0:
        scores = [y - travel_cost_weight * x for x, y in zip(all_x, all_y)]
        c_vals = _nice_ticks(min(scores), max(scores), count=4)
        for c in c_vals:
            # Line y = c + lambda * x clipped to [xmin, xmax] x [ymin, ymax]
            pts_clip: list[tuple[float, float]] = []
            for x_test in (xmin, xmax):
                y_test = c + travel_cost_weight * x_test
                if ymin <= y_test <= ymax:
                    pts_clip.append((x_test, y_test))
            for y_test in (ymin, ymax):
                x_test = (y_test - c) / travel_cost_weight
                if xmin < x_test < xmax:
                    pts_clip.append((x_test, y_test))
            if len(pts_clip) >= 2:
                pts_clip.sort(key=lambda p: p[0])
                p0 = (tx(pts_clip[0][0]), ty(pts_clip[0][1]))
                p1 = (tx(pts_clip[-1][0]), ty(pts_clip[-1][1]))
                draw.line([p0, p1], fill=(203, 213, 225, 200), width=scale)

    # Individual seed scatter points (semi-transparent)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    means_list: list[tuple[str, int, float, float, float, float]] = []
    for idx, pname in enumerate(policy_names):
        ptapes = grouped.get(pname, [])
        if not ptapes:
            continue
        color = _policy_color(pname, idx)
        xs = np.array([effective_episode_travel(t) for t in ptapes], dtype=np.float64)
        ys = np.array([t.final_psnr for t in ptapes], dtype=np.float64)
        r_dot = 4 * scale
        for xv, yv in zip(xs, ys):
            cx, cy = tx(float(xv)), ty(float(yv))
            odraw.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot], fill=(*color, 95))
        mx, my = float(np.mean(xs)), float(np.mean(ys))
        sx = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
        sy = float(np.std(ys, ddof=1)) if len(ys) > 1 else 0.0
        means_list.append((pname, idx, mx, my, sx, sy))
    canvas.alpha_composite(overlay)
    draw = ImageDraw.Draw(canvas)

    # Compute Pareto-optimal frontier over policy means (minimize travel x, maximize PSNR y)
    sorted_means = sorted(means_list, key=lambda item: (item[2], -item[3]))
    frontier: list[tuple[float, float]] = []
    best_y = -float("inf")
    for _pname, _idx, mx, my, _sx, _sy in sorted_means:
        if my > best_y + 1e-9:
            frontier.append((mx, my))
            best_y = my

    if len(frontier) >= 2:
        fpts = [(tx(x), ty(y)) for x, y in frontier]
        # Dashed frontier line
        for (ax, ay), (bx, by) in pairwise(fpts):
            dist = float(np.hypot(bx - ax, by - ay))
            n_seg = max(1, int(dist / (10 * scale)))
            for s in range(0, n_seg, 2):
                t0 = s / n_seg
                t1 = min(1.0, (s + 1) / n_seg)
                draw.line(
                    [(ax + t0 * (bx - ax), ay + t0 * (by - ay)), (ax + t1 * (bx - ax), ay + t1 * (by - ay))],
                    fill=(15, 23, 42, 220),
                    width=2 * scale,
                )

    # Error bars + mean markers + labels
    for pname, idx, mx, my, sx, sy in means_list:
        color = _policy_color(pname, idx)
        cx, cy = tx(mx), ty(my)
        if sx > 0:
            x_lo, x_hi = tx(max(xmin, mx - sx)), tx(min(xmax, mx + sx))
            draw.line([(x_lo, cy), (x_hi, cy)], fill=(*color, 210), width=int(1.8 * scale))
        if sy > 0:
            y_lo, y_hi = ty(max(ymin, my - sy)), ty(min(ymax, my + sy))
            draw.line([(cx, y_lo), (cx, y_hi)], fill=(*color, 210), width=int(1.8 * scale))
        r_big = 7 * scale
        draw.ellipse(
            [cx - r_big, cy - r_big, cx + r_big, cy + r_big],
            fill=(*color, 255),
            outline=(15, 23, 42, 255),
            width=int(1.8 * scale),
        )
        lbl = _display_name(pname)
        bbox = draw.textbbox((0, 0), lbl, font=font_annot)
        tw = bbox[2] - bbox[0]
        lx = cx + 10 * scale if cx + 12 * scale + tw < px1 else cx - 10 * scale - tw
        ly = cy - 16 * scale if cy - 18 * scale > py0 else cy + 10 * scale
        draw.text((lx, ly), lbl, fill=(15, 23, 42, 255), font=font_annot)

    # Corner indicator: "Better (Low Travel, High PSNR)"
    hint = "Better: Low Travel, High PSNR"
    if travel_cost_weight > 0:
        hint += f"  (iso-lines: λ={travel_cost_weight:.2f})"
    draw.text((px0 + 10 * scale, py0 + 8 * scale), hint, fill=(71, 85, 105, 255), font=font_tick)

    # Border & axis labels
    draw.rectangle([px0, py0, px1, py1], outline=(51, 65, 85, 255), width=int(1.5 * scale))

    xlabel = "Total Camera Travel Distance (lower is better)"
    xbbox = draw.textbbox((0, 0), xlabel, font=font_axis)
    draw.text(((px0 + px1 - (xbbox[2] - xbbox[0])) // 2, py1 + 30 * scale), xlabel, fill=(30, 41, 59, 255), font=font_axis)

    ylabel = "Final Held-Out PSNR (dB)"
    ybbox = draw.textbbox((0, 0), ylabel, font=font_axis)
    yw, yh = ybbox[2] - ybbox[0] + 8, ybbox[3] - ybbox[1] + 8
    y_img = Image.new("RGBA", (yw, yh), (0, 0, 0, 0))
    ImageDraw.Draw(y_img).text((4, 2), ylabel, fill=(30, 41, 59, 255), font=font_axis)
    y_rot = y_img.rotate(90, expand=True)
    canvas.alpha_composite(y_rot, (16 * scale, (py0 + py1 - y_rot.height) // 2))

    final_img = canvas.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(dest, format="PNG")
    return dest


# ---------------------------------------------------------------------------
# Side-by-Side Held-Out Render + Amplified L1 Error Heatmap Strip
# ---------------------------------------------------------------------------


def _inferno_colormap(t: np.ndarray) -> np.ndarray:
    """Map scalar values in [0, 1] to perceptually uniform Inferno-like RGB uint8."""
    t_clipped = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.0, 0.0, 4.0],  # Near-black
            [87.0, 16.0, 110.0],  # Deep purple
            [188.0, 55.0, 84.0],  # Magenta-crimson
            [249.0, 142.0, 9.0],  # Bright orange
            [252.0, 255.0, 164.0],  # Pale yellow
        ],
        dtype=np.float32,
    )
    out = np.empty((*t_clipped.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t_clipped, stops, colors[:, c])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _to_float_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def render_policy_comparison_strip(
    gt_image: np.ndarray,
    policy_renders: Sequence[tuple[str, np.ndarray, float]],
    out_path: str | Path,
    *,
    title: str = "",
    error_amplification: float = 4.0,
) -> Path:
    """Render side-by-side GT vs. policy held-out renders with amplified L1 error heatmaps.

    Parameters
    ----------
    gt_image:
        Ground-truth held-out RGB image `(H, W, 3)` in `[0, 1]`.
    policy_renders:
        Sequence of `(policy_name, rendered_rgb, psnr_db)`.
    out_path:
        Destination PNG file path.
    title:
        Optional banner title at the top of the strip.
    error_amplification:
        Multiplier applied to mean-channel L1 error before Inferno colormapping.
    """
    if not policy_renders:
        raise ValueError("Cannot render policy comparison strip with zero policy renders.")

    gt = _to_float_rgb(gt_image)
    gt_h, gt_w = gt.shape[:2]
    gt_u8 = np.clip(np.rint(gt * 255.0), 0, 255).astype(np.uint8)
    gt_pil = Image.fromarray(gt_u8, mode="RGB")

    # Ensure tiles are large enough for crisp badges
    tile_w = max(220, gt_w)
    tile_h = round(gt_h * (tile_w / gt_w))
    if (gt_w, gt_h) != (tile_w, tile_h):
        gt_pil = gt_pil.resize((tile_w, tile_h), Image.Resampling.BILINEAR)

    n_cols = 1 + len(policy_renders)
    pad = 10
    title_h = 34 if title else 0
    header_h = 28
    sub_header_h = 24

    total_w = n_cols * tile_w + (n_cols + 1) * pad
    total_h = title_h + pad + header_h + tile_h + pad + sub_header_h + tile_h + pad

    canvas = Image.new("RGB", (total_w, total_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(16, bold=True)
    font_hdr = _load_font(13, bold=True)
    font_sub = _load_font(11)

    if title:
        draw.text((pad, 8), title, fill=(241, 245, 249), font=font_title)

    y_hdr1 = title_h + pad
    y_row1 = y_hdr1 + header_h
    y_hdr2 = y_row1 + tile_h + pad
    y_row2 = y_hdr2 + sub_header_h

    # Column 0: Ground Truth + Error Colorbar legend panel
    x0 = pad
    draw.rectangle([x0, y_hdr1, x0 + tile_w, y_row1 - 2], fill=(30, 41, 59))
    draw.text((x0 + 8, y_hdr1 + 6), "Held-Out Ground Truth", fill=(248, 250, 252), font=font_hdr)
    canvas.paste(gt_pil, (x0, y_row1))

    draw.rectangle([x0, y_hdr2, x0 + tile_w, y_row2 - 2], fill=(30, 41, 59))
    draw.text(
        (x0 + 8, y_hdr2 + 5),
        f"L1 Error Scale ({error_amplification:.0f}x amp.)",
        fill=(226, 232, 240),
        font=font_sub,
    )
    # Build colorbar panel in bottom-left cell
    draw.rectangle([x0, y_row2, x0 + tile_w, y_row2 + tile_h], fill=(22, 30, 46))
    bar_w = int(tile_w * 0.78)
    bar_h = max(18, tile_h // 6)
    bar_x = x0 + (tile_w - bar_w) // 2
    bar_y = y_row2 + (tile_h - bar_h) // 2 - 8
    grad = np.linspace(0.0, 1.0, bar_w, dtype=np.float32)[None, :]
    grad_2d = np.repeat(grad, bar_h, axis=0)
    bar_rgb = _inferno_colormap(grad_2d)
    canvas.paste(Image.fromarray(bar_rgb, mode="RGB"), (bar_x, bar_y))
    draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], outline=(148, 163, 184), width=1)
    max_err = 1.0 / max(1e-6, float(error_amplification))
    draw.text((bar_x, bar_y + bar_h + 8), "0.00", fill=(203, 213, 225), font=font_sub)
    mid_lbl = f"{0.5 * max_err:.2f}"
    mb = draw.textbbox((0, 0), mid_lbl, font=font_sub)
    draw.text((bar_x + (bar_w - (mb[2] - mb[0])) // 2, bar_y + bar_h + 8), mid_lbl, fill=(203, 213, 225), font=font_sub)
    hi_lbl = f">={max_err:.2f}"
    hb = draw.textbbox((0, 0), hi_lbl, font=font_sub)
    draw.text((bar_x + bar_w - (hb[2] - hb[0]), bar_y + bar_h + 8), hi_lbl, fill=(203, 213, 225), font=font_sub)
    draw.text(
        (bar_x, bar_y - 22),
        "Mean RGB |Render - GT|",
        fill=(226, 232, 240),
        font=font_sub,
    )

    # Policy columns
    for col_idx, (policy_name, render_rgb, psnr_db) in enumerate(policy_renders, start=1):
        x = pad + col_idx * (tile_w + pad)
        ren = _to_float_rgb(render_rgb)
        ren_u8 = np.clip(np.rint(ren * 255.0), 0, 255).astype(np.uint8)
        ren_pil = Image.fromarray(ren_u8, mode="RGB")
        if ren.shape[:2] != (gt_h, gt_w):
            ren_pil_resized = ren_pil.resize((gt_w, gt_h), Image.Resampling.BILINEAR)
            ren_cmp = np.asarray(ren_pil_resized, dtype=np.float32) / 255.0
        else:
            ren_cmp = ren

        l1_map = np.mean(np.abs(ren_cmp - gt), axis=-1)
        mae = float(np.mean(l1_map))
        err_rgb = _inferno_colormap(l1_map * float(error_amplification))
        err_pil = Image.fromarray(err_rgb, mode="RGB")

        if ren_pil.size != (tile_w, tile_h):
            ren_pil = ren_pil.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        if err_pil.size != (tile_w, tile_h):
            err_pil = err_pil.resize((tile_w, tile_h), Image.Resampling.BILINEAR)

        accent = _policy_color(policy_name, col_idx - 1)
        draw.rectangle([x, y_hdr1, x + tile_w, y_row1 - 2], fill=(30, 41, 59))
        draw.rectangle([x, y_hdr1, x + 5, y_row1 - 2], fill=accent)
        hdr_text = f"{_display_name(policy_name)} | {psnr_db:.2f} dB"
        draw.text((x + 10, y_hdr1 + 6), hdr_text, fill=(248, 250, 252), font=font_hdr)
        canvas.paste(ren_pil, (x, y_row1))

        draw.rectangle([x, y_hdr2, x + tile_w, y_row2 - 2], fill=(30, 41, 59))
        draw.text(
            (x + 8, y_hdr2 + 5),
            f"L1 Error Heatmap | MAE {mae:.4f}",
            fill=(226, 232, 240),
            font=font_sub,
        )
        canvas.paste(err_pil, (x, y_row2))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")
    return dest
