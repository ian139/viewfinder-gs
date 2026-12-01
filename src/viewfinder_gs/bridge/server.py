"""Lightweight local HTTP server & research HUD backend for Viewfinder-GS Live Coach."""

from __future__ import annotations

import argparse
import io
import json
import math
import threading
import time
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from viewfinder_gs.bridge.hud import HUD_HTML
from viewfinder_gs.bridge.live_adapter import (
    CameraPose,
    CoachingInstruction,
    LiveAdapter,
)
from viewfinder_gs.env.baselines import BasePolicy, make_policy
from viewfinder_gs.env.registry import ModelEntry, discover_models, inspect_checkpoint

_SH_C0 = 0.28209479177387814
_MAX_POINTCLOUD_POINTS = 2500


def _split_labeled_spec(spec: str) -> tuple[str | None, str]:
    """Split optional ``label=spec`` syntax into ``(label, raw_spec)``."""
    cleaned = str(spec).strip()
    if "=" in cleaned:
        prefix, rest = cleaned.split("=", 1)
        if prefix.strip() and rest.strip() and "/" not in prefix and "\\" not in prefix:
            return prefix.strip(), rest.strip()
    return None, cleaned


def _normalize_policy_spec(spec: str) -> str:
    """Normalize a CLI/UI policy spec, inferring prefixes for bare checkpoint paths."""
    _, cleaned = _split_labeled_spec(spec)
    if not cleaned:
        return "coverage"
    if ":" not in cleaned:
        low = cleaned.lower()
        if low.endswith((".pt", ".pth")):
            p = Path(cleaned)
            if p.exists() and p.is_file():
                try:
                    return inspect_checkpoint(p).spec
                except (OSError, ValueError, TypeError, RuntimeError):
                    return f"attention:{cleaned}"
            return f"attention:{cleaned}"
        if low.endswith(".zip"):
            return f"ppo:{cleaned}"
    return cleaned


def _policy_display_label(spec: str) -> str:
    """Return a compact, readable label for the HUD policy selector."""
    if spec.startswith("visual:"):
        stem = Path(spec[len("visual:") :]).stem
        return f"Visual PPO ({stem})"
    if spec.startswith("attention:"):
        stem = Path(spec[len("attention:") :]).stem
        return f"Attention PPO ({stem})"
    if spec.startswith("ppo:"):
        stem = Path(spec[len("ppo:") :]).stem
        return f"Maskable PPO ({stem})"
    labels = {
        "coverage": "Coverage Heuristic",
        "farthest": "Farthest View",
        "fps": "Pose Coverage (FPS)",
        "uncertainty": "Uncertainty (3DGS)",
        "random": "Random Baseline",
    }
    return labels.get(spec, spec)


def _supports_uncertainty_policy() -> bool:
    """Return True if `make_policy('uncertainty')` is available in `env.baselines`."""
    try:
        make_policy("uncertainty", seed=0)
        return True
    except ValueError:
        return False


GAME_TRAVEL_PTS_PER_RADIUS = 10.0
"""Game-mode travel penalty: points lost per scene-radius of camera travel."""
GAME_HINT_PENALTY = 30
"""Game-mode penalty: points lost per hint (peeking at the AI's suggestion)."""


SPLAT_FLOATS = 22
"""Floats per exported splat: xyz, 3D covariance (c00 c01 c02 c11 c12 c22), base rgb
(unclamped ``0.5 + C0 * sh0``), alpha, then 3 RGB degree-1 SH coefficients."""


def pack_splats(
    records: np.ndarray,
    center: np.ndarray,
    radius: float,
    *,
    sh_rest: np.ndarray | None = None,
    min_alpha: float = 0.02,
    max_splats: int = 200_000,
) -> bytes:
    """Pack Gaussian records into little-endian float32 rows of ``SPLAT_FLOATS`` for the
    in-browser viewer. Positions/covariances are in the HUD's normalized scene space
    ``(p - center) / radius``; colour is the view-independent (SH band 0) colour."""
    if records.shape[0] == 0:
        return b""
    r = max(float(radius), 1e-6)
    alpha = 1.0 / (1.0 + np.exp(-np.clip(records["opacity"].astype(np.float64), -30, 30)))
    pos = (records["mean"].astype(np.float64) - np.asarray(center, np.float64)[None, :]) / r
    scale = np.exp(np.clip(records["log_scale"].astype(np.float64), -20.0, 10.0)) / r
    keep = (alpha >= min_alpha) & np.all(np.isfinite(pos), axis=1) & (np.linalg.norm(pos, axis=1) < 8.0)
    keep &= np.all(np.isfinite(scale), axis=1)
    idx = np.nonzero(keep)[0]
    if idx.size > max_splats:
        idx = idx[np.argsort(-alpha[idx])[:max_splats]]
    pos, scale, alpha = pos[idx], np.minimum(scale[idx], 4.0), alpha[idx]
    q = records["rot_quat"][idx].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)
    m = rot * scale[:, None, :]
    cov = m @ m.transpose(0, 2, 1)
    rgb = records["sh0"][idx].astype(np.float64) * _SH_C0 + 0.5
    out = np.zeros((idx.size, SPLAT_FLOATS), dtype="<f4")
    if sh_rest is not None and sh_rest.shape[0] == records.shape[0] and sh_rest.shape[1] >= 9:
        out[:, 13:22] = np.nan_to_num(sh_rest[idx, :9].astype(np.float64))
    out[:, 0:3] = pos
    out[:, 3] = cov[:, 0, 0]
    out[:, 4] = cov[:, 0, 1]
    out[:, 5] = cov[:, 0, 2]
    out[:, 6] = cov[:, 1, 1]
    out[:, 7] = cov[:, 1, 2]
    out[:, 8] = cov[:, 2, 2]
    out[:, 9:12] = rgb
    out[:, 12] = alpha
    return out.tobytes()


def game_score(psnr: float, travel_norm: float, start_psnr: float = 0.0) -> int:
    """Game-mode score: 100 points per dB of held-out PSNR gained since the shared
    first photo, minus a travel penalty. Starts at 0 every round."""
    gained = float(psnr) - float(start_psnr)
    return round(100.0 * gained - GAME_TRAVEL_PTS_PER_RADIUS * float(travel_norm))


def _array_to_png_bytes(img: np.ndarray) -> bytes:
    """Encode an `(H, W, 3)` float32 `[0, 1]` or uint8 RGB image to PNG bytes."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _render_synthetic_preview_png(
    *,
    kind: str,
    scene_name: str,
    captured_count: int,
    budget: int,
    coverage_pct: float,
    psnr: float,
    ssim: float,
    candidate_positions: np.ndarray,
    scene_center: np.ndarray,
    captured_indices: Sequence[int],
    target_index: int | None,
    instruction_text: str | None = None,
) -> bytes:
    """Render a minimal neutral synthetic preview PNG when no COLMAP scene is loaded."""
    w, h = 420, 260
    bg = (241, 241, 239)
    line = (227, 227, 223)
    line_strong = (201, 201, 196)
    wedge_fill = (231, 231, 226)
    ink = (28, 28, 26)
    ink2 = (95, 95, 90)
    ink3 = (162, 162, 156)
    accent = (217, 80, 42)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Subtle radial hairline grid
    cx, cy = w // 2, h // 2 + 2
    max_r = min(w, h) * 0.34
    for frac in (0.35, 0.7, 1.0):
        r = max_r * frac
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=line, width=1)
    draw.line((cx - max_r, cy, cx + max_r, cy), fill=line, width=1)
    draw.line((cx, cy - max_r, cx, cy + max_r), fill=line, width=1)

    # Azimuth sector wedges showing reconstructed angular coverage
    cap_set = {int(i) for i in captured_indices}
    n_sectors = 12
    covered_sectors: set[int] = set()
    rel = candidate_positions - scene_center[None, :]
    max_xz = float(np.max(np.hypot(rel[:, 0], rel[:, 2]))) if len(rel) > 0 else 1.0
    max_xz = max(max_xz, 1e-4)

    for idx in cap_set:
        if 0 <= idx < len(rel):
            az = math.atan2(float(rel[idx, 2]), float(rel[idx, 0]))
            if az < 0:
                az += 2.0 * math.pi
            covered_sectors.add(min(n_sectors - 1, int((az / (2.0 * math.pi)) * n_sectors)))

    for sec in covered_sectors:
        a0 = sec * (360.0 / n_sectors)
        a1 = (sec + 1) * (360.0 / n_sectors)
        r_fill = max_r * 0.92
        draw.pieslice(
            (cx - r_fill, cy - r_fill, cx + r_fill, cy + r_fill),
            start=a0,
            end=a1,
            fill=wedge_fill,
            outline=line_strong,
        )

    # Center subject marker
    draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(250, 250, 249), outline=ink2, width=1)

    # Plot candidate viewpoints
    for idx in range(len(rel)):
        px = cx + (float(rel[idx, 0]) / max_xz) * max_r * 0.88
        py = cy + (float(rel[idx, 2]) / max_xz) * max_r * 0.88
        if target_index is not None and idx == target_index:
            if kind == "target":
                draw.line((px, py, cx, cy), fill=accent, width=1)
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), outline=accent, width=1)
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=accent)
        elif idx in cap_set:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=ink)
        else:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=ink3)

    # Minimal neutral header & footer text with hairline dividers (no dark banners)
    title = (
        f"Held-out · {scene_name}"
        if kind == "witness"
        else f"Next #{target_index if target_index is not None else 'done'} · {scene_name}"
    )
    draw.text((12, 8), title, fill=ink2)
    draw.line((12, 24, w - 12, 24), fill=line, width=1)

    draw.line((12, h - 24, w - 12, h - 24), fill=line, width=1)
    if kind == "witness":
        footer = (
            f"{captured_count}/{budget} shots · {coverage_pct:.0f}% cov · "
            f"{psnr:.1f} dB · SSIM {ssim:.2f}"
        )
    else:
        footer = (instruction_text or "All shots captured")[:62]
    draw.text((12, h - 18), footer, fill=ink2)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _build_synthetic_pointcloud(max_points: int = 720) -> list[list[float]]:
    """Generate a colorful normalized 3D torus-knot + pedestal point cloud for demo ring mode."""
    n_knot = max(120, int(max_points * 0.78))
    n_base = max(40, max_points - n_knot)
    points: list[list[float]] = []

    t = np.linspace(0.0, 2.0 * np.pi, n_knot, endpoint=False)
    p, q = 2.0, 3.0
    r_major = 0.28
    r_tube = 0.08
    for i, ang in enumerate(t):
        rad = r_major + 0.11 * math.cos(q * ang)
        x = rad * math.cos(p * ang)
        z = rad * math.sin(p * ang)
        y = 0.14 * math.sin(q * ang) + 0.06
        # Add subtle cross-section jitter for volume
        phi = (i * 2.39996) % (2.0 * math.pi)
        x += r_tube * 0.35 * math.cos(phi)
        y += r_tube * 0.35 * math.sin(phi)
        # Smooth cyan -> violet -> amber RGB gradient
        u = i / float(n_knot)
        r = 0.25 + 0.70 * (0.5 + 0.5 * math.sin(2.0 * math.pi * u + 0.2))
        g = 0.45 + 0.45 * (0.5 + 0.5 * math.sin(2.0 * math.pi * u + 2.1))
        b = 0.55 + 0.42 * (0.5 + 0.5 * math.sin(2.0 * math.pi * u + 4.0))
        points.append([round(x, 4), round(y, 4), round(z, 4), round(r, 3), round(g, 3), round(b, 3)])

    # Pedestal ring
    rng = np.random.default_rng(7)
    for _ in range(n_base):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(np.sqrt(rng.uniform(0.0, 1.0)) * 0.44)
        x = rad * math.cos(ang)
        z = rad * math.sin(ang)
        y = -0.18
        shade = 0.24 + 0.18 * (1.0 - rad / 0.44)
        points.append([round(x, 4), round(y, 4), round(z, 4), round(shade, 3), round(shade + 0.06, 3), round(shade + 0.14, 3)])

    return points


class LiveCoachSession:
    """Thread-safe stateful capture session backing the Live Coach HTTP API."""

    def __init__(
        self,
        *,
        policy_spec: str = "coverage",
        policy: BasePolicy | None = None,
        budget: int = 15,
        seed: int = 0,
        scene_path: str | Path | None = None,
        backend: str = "mock",
        checkpoints: Sequence[str] = (),
        models_dir: str | Path | None = None,
        plays_dir: str | Path | None = None,
        travel_cost: float = 0.0,
        scene_radius: float = 2.5,
        num_candidates: int = 24,
        downsample: int = 4,
        steps_per_view: int = 80,
        init_steps: int = 80,
        max_splats: int = 200_000,
        eval_subsample: int | None = 8,
        init_mode: str = "random_cloud",
        sh_degree: int = 1,
        scenes: Sequence[str | Path] = (),
    ) -> None:
        if backend not in {"mock", "perf-gs"}:
            raise ValueError(f"Unsupported backend={backend!r}; expected 'mock' or 'perf-gs'.")
        if backend == "perf-gs" and scene_path is None:
            raise ValueError("backend='perf-gs' requires --scene <colmap_scene_dir>.")
        if init_mode not in {"random_cloud", "colmap"}:
            raise ValueError(
                f"Unsupported init_mode={init_mode!r}; expected 'random_cloud' or 'colmap'."
            )

        self._lock = threading.Lock()
        self._closed = False
        self.policy_spec = _normalize_policy_spec(policy_spec)
        self.budget = int(budget)
        self.seed = int(seed)
        self.backend = str(backend)
        self.travel_cost = float(travel_cost)
        self._scene_path = Path(scene_path) if scene_path is not None else None
        self._scene_radius = float(scene_radius)
        self._num_candidates = int(num_candidates)
        self._downsample = int(downsample)
        self._steps_per_view = max(1, int(steps_per_view))
        self._init_steps = max(1, int(init_steps))
        self._max_splats = int(max_splats)
        self._eval_subsample = eval_subsample
        self._init_mode = str(init_mode)
        self._sh_degree = int(sh_degree)

        self._scene: Any = None
        self._trainer: Any = None
        # Scenes the player may switch between (by name). The startup scene is always included.
        self._scenes: dict[str, Path] = {}
        for sp in [*([self._scene_path] if self._scene_path is not None else []), *map(Path, scenes)]:
            self._scenes.setdefault(sp.name, sp)
        self._witness_cam_idx: int | None = None
        self._injected_policy = policy
        self._policy_cache: dict[str, BasePolicy] = {}
        self._render_cache: dict[tuple[int, str], bytes] = {}
        self._pointcloud_cache: dict[str, Any] | None = None
        self._state_version: int = 0
        self._match: dict[str, Any] | None = None
        self._match_pngs: dict[str, bytes] = {}
        self._match_splats: dict[str, bytes] = {}
        self._match_id: int = 0
        self._ghost: dict[str, Any] | None = None
        self._plays_dir: Path | None = Path(plays_dir) if plays_dir is not None else None

        self._has_uncertainty = _supports_uncertainty_policy()
        self._models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self._explicit_policies: list[str] = []
        self._registered_policies: list[str] = []
        self._custom_policy_labels: dict[str, str] = {}
        self._discovered_models: list[ModelEntry] = []
        self._alias_to_spec: dict[str, str] = {}
        self._register_policy_spec(self.policy_spec, explicit=True)
        for ckpt in checkpoints:
            self._register_policy_spec(ckpt, explicit=True)
        self._refresh_models_unlocked()
        if self.policy_spec in self._alias_to_spec:
            self.policy_spec = self._alias_to_spec[self.policy_spec]

        self._load_scene_unlocked(self._scene_path)

        self.adapter: LiveAdapter = self._build_adapter(
            policy if policy is not None else self._get_or_create_policy(self.policy_spec)
        )
        self.captured_indices: list[int] = []
        self.captured_poses: list[CameraPose] = []
        self.current_pose: CameraPose = CameraPose([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])
        self.history: list[dict[str, Any]] = []
        self.total_travel_m: float = 0.0
        self.current_psnr: float = 0.0
        self.current_ssim: float = 0.0
        self.last_delta_psnr: float = 0.0
        self.n_gaussians: int = 0
        self.last_step_time_s: float = 0.0
        self.total_iters: int = 0
        self.recommendation: CoachingInstruction | None = None

        self.reset()

    def _load_scene_unlocked(self, scene_path: Path | None) -> None:
        """(Re)load a scene and its trainer, dropping everything tied to the previous one."""
        if self._trainer is not None:
            self._trainer.close()
            self._trainer = None
        self._scene = None
        self._witness_cam_idx = None
        self._scene_path = scene_path
        self._render_cache = {}
        self._pointcloud_cache = None
        self._match = None
        self._match_pngs = {}
        self._match_splats = {}
        self._ghost = None
        self._ceiling = None
        self._ready_hist = []
        if scene_path is None:
            return
        from viewfinder_gs.core.scene import SceneBundle

        self._scene = SceneBundle.load(scene_path, downsample=self._downsample, load_images=True)
        if self._scene.eval_indices:
            self._witness_cam_idx = int(self._scene.eval_indices[len(self._scene.eval_indices) // 2])
        if self.backend == "perf-gs":
            from viewfinder_gs.core.trainer import IncrementalGSTrainer

            self._trainer = IncrementalGSTrainer(
                self._scene,
                max_splats=self._max_splats,
                eval_subsample=self._eval_subsample,
                init_mode=self._init_mode,
                sh_degree=self._sh_degree,
            )
        else:
            from viewfinder_gs.core.mock import MockGSTrainer

            self._trainer = MockGSTrainer(
                self._scene, max_splats=self._max_splats, eval_subsample=self._eval_subsample
            )

    def switch_scene(
        self, scene: str, *, budget: int | None = None, seed: int | None = None
    ) -> dict[str, Any]:
        """Load another registered scene (by name) and start a fresh capture on it."""
        with self._lock:
            if scene not in self._scenes:
                raise ValueError(f"Unknown scene {scene!r}; choose one of {sorted(self._scenes)}.")
            path = self._scenes[scene]
            if path != self._scene_path:
                self._load_scene_unlocked(path)
                self._bump_version_unlocked()
        return self.reset(budget=budget, seed=seed)

    def _register_policy_spec(self, spec: str, *, explicit: bool = False) -> str:
        label, _ = _split_labeled_spec(spec)
        norm = _normalize_policy_spec(spec)
        if label:
            self._custom_policy_labels[norm] = label
        base_set = {"coverage", "farthest", "fps", "random", "uncertainty"}
        if norm not in base_set:
            if norm not in self._registered_policies:
                self._registered_policies.append(norm)
            if explicit and norm not in self._explicit_policies:
                self._explicit_policies.append(norm)
        return norm

    def _resolve_policy_spec_unlocked(self, spec: str) -> str:
        cleaned = str(spec).strip()
        if cleaned in self._alias_to_spec:
            return self._alias_to_spec[cleaned]
        return _normalize_policy_spec(cleaned)

    def _refresh_models_unlocked(self) -> list[ModelEntry]:
        if self._models_dir is None:
            return list(self._discovered_models)

        discovered = discover_models(self._models_dir)
        self._discovered_models = discovered
        self._alias_to_spec = {entry.alias: entry.spec for entry in discovered}

        # Rebuild registered policy list: keep explicit + active specs, then discovered zoo
        rebuilt: list[str] = []
        for spec in self._explicit_policies:
            if spec not in rebuilt:
                rebuilt.append(spec)
        base_set = {"coverage", "farthest", "fps", "random", "uncertainty"}
        if self.policy_spec not in base_set and self.policy_spec not in rebuilt:
            rebuilt.append(self.policy_spec)
        for entry in discovered:
            if entry.spec not in rebuilt:
                rebuilt.append(entry.spec)
            self._custom_policy_labels.setdefault(entry.spec, entry.label)
        self._registered_policies = rebuilt
        return list(discovered)

    def _serialize_models_unlocked(self) -> dict[str, Any]:
        avail = self.available_policies
        return {
            "models_dir": str(self._models_dir) if self._models_dir is not None else None,
            "count": len(self._discovered_models),
            "models": [entry.to_dict() for entry in self._discovered_models],
            "available_policies": avail,
            "policy_labels": {
                spec: self._custom_policy_labels.get(spec, _policy_display_label(spec))
                for spec in avail
            },
        }

    def get_models(self) -> dict[str, Any]:
        """Return currently discovered Model Zoo entries and available policies."""
        with self._lock:
            return self._serialize_models_unlocked()

    def refresh_models(self) -> dict[str, Any]:
        """Re-scan `--models-dir` live so newly trained checkpoints appear without restart."""
        with self._lock:
            self._refresh_models_unlocked()
            return self._serialize_models_unlocked()

    def _get_or_create_policy(self, spec: str) -> BasePolicy:
        norm = self._resolve_policy_spec_unlocked(spec)
        # Cache checkpoint policies (PyTorch / SB3) so live switching is instant.
        if norm.startswith(("visual:", "attention:", "ppo:")):
            if norm not in self._policy_cache:
                self._policy_cache[norm] = make_policy(norm, seed=self.seed)
            return self._policy_cache[norm]
        return make_policy(norm, seed=self.seed)

    def _build_adapter(self, policy: BasePolicy) -> LiveAdapter:
        if self._scene is not None:
            return LiveAdapter.from_scene(
                policy,
                self._scene,
                budget=self.budget,
                max_splats=self._max_splats,
            )
        return LiveAdapter(
            policy,
            scene_center=(0.0, 0.0, 0.0),
            scene_radius=self._scene_radius,
            budget=self.budget,
            num_candidates=self._num_candidates,
            max_splats=self._max_splats,
            scene_name="demo-object-ring",
        )

    @property
    def available_policies(self) -> list[str]:
        base = ["fps", "coverage", "farthest", "random"]
        if self._has_uncertainty:
            base.insert(1, "uncertainty")
        ordered: list[str] = []
        for spec in self._registered_policies:
            if spec not in ordered:
                ordered.append(spec)
        for spec in base:
            if spec not in ordered:
                ordered.append(spec)
        return ordered

    def _compute_recon_features_unlocked(self) -> np.ndarray | None:
        """Compute optional 3DGS visibility features if `core.visibility` is available."""
        if self._trainer is None or self._scene is None:
            return None
        if not hasattr(self._trainer, "get_active_gaussians_sample"):
            return None
        try:
            from viewfinder_gs.core.visibility import (
                compute_candidate_visibility_features,
            )
        except ImportError:
            return None

        try:
            means, opacities = self._trainer.get_active_gaussians_sample(max_points=4096)
            captured_cam_indices = [
                int(self._scene.candidate_indices[idx])
                for idx in self.captured_indices
                if 0 <= idx < self._scene.n_candidates
            ]
            return np.asarray(
                compute_candidate_visibility_features(
                    self._scene,
                    self._scene.candidate_indices,
                    captured_cam_indices,
                    means,
                    opacities,
                ),
                dtype=np.float32,
            )
        except (RuntimeError, ValueError, TypeError):
            return None

    def _is_visual_policy_unlocked(self) -> bool:
        """Return True if the active policy is a vision-conditioned `VisualPointerPolicy`."""
        policy = self.adapter.policy
        if self.policy_spec.startswith("visual:"):
            return True
        if bool(getattr(policy, "uses_visual_probe", False)):
            return True
        return type(policy).__name__ == "VisualPointerPolicy"

    def _compute_visual_probe_unlocked(
        self,
        recon_features: np.ndarray | None,
    ) -> Any | None:
        """Probe live candidate renders from the current 3DGS model for visual policies."""
        if not self._is_visual_policy_unlocked():
            return None
        if self._trainer is None or self._scene is None:
            return None
        try:
            from viewfinder_gs.core.render_probe import probe_candidate_renders
        except ImportError:
            return None

        try:
            obs, action_mask = self.adapter.build_observation(
                self.current_pose,
                self.captured_poses,
                captured_indices=self.captured_indices,
                current_psnr=self.current_psnr,
                current_ssim=self.current_ssim,
                last_delta_psnr=self.last_delta_psnr,
                n_gaussians=self.n_gaussians,
                cumulative_travel_m=self.total_travel_m,
                recon_features=recon_features,
            )
            if not np.any(action_mask):
                return None

            meta = getattr(self.adapter.policy, "metadata", None) or {}
            probe_k = int(meta.get("visual_probe_k", 16))
            probe_size = meta.get("visual_probe_size", (36, 64))
            if isinstance(probe_size, (list, tuple)) and len(probe_size) == 2:
                height, width = int(probe_size[0]), int(probe_size[1])
            else:
                height, width = 36, 64

            return probe_candidate_renders(
                self._trainer,
                self._scene,
                self._scene.candidate_indices,
                action_mask,
                obs["candidate_features"],
                probe_k=probe_k,
                height=height,
                width=width,
            )
        except (RuntimeError, ValueError, TypeError):
            return None

    def _recompute_recommendation_unlocked(self) -> None:
        recon_feats = self._compute_recon_features_unlocked()
        visual_probe = self._compute_visual_probe_unlocked(recon_feats)
        self.recommendation = self.adapter.recommend_next_view(
            self.current_pose,
            self.captured_poses,
            captured_indices=self.captured_indices,
            current_psnr=self.current_psnr,
            current_ssim=self.current_ssim,
            last_delta_psnr=self.last_delta_psnr,
            n_gaussians=self.n_gaussians,
            cumulative_travel_m=self.total_travel_m,
            recon_features=recon_feats,
            visual_probe=visual_probe,
        )

    def _bump_version_unlocked(self) -> None:
        self._state_version += 1
        self._render_cache.clear()

    def _synthetic_metrics_unlocked(self) -> tuple[float, float, int]:
        cov_frac = self._estimate_coverage_pct() / 100.0
        n_shots = len(self.captured_poses)
        psnr = 13.0 + 12.5 * cov_frac + 1.8 * math.log1p(n_shots)
        ssim = min(0.96, 0.42 + 0.44 * cov_frac + 0.04 * math.log1p(n_shots))
        n_gauss = min(self._max_splats, 4500 + n_shots * 1400)
        return float(psnr), float(ssim), int(n_gauss)

    def switch_policy(
        self,
        policy_spec: str,
        *,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Switch active policy (in-place by default, or resetting the episode if `reset=True`)."""
        with self._lock:
            norm = self._resolve_policy_spec_unlocked(policy_spec)
        if reset:
            return self.reset(policy_spec=norm)
        with self._lock:
            self._register_policy_spec(norm)
            active_policy = self._get_or_create_policy(norm)
            active_policy.reset(seed=self.seed)
            self.policy_spec = norm
            self._injected_policy = None
            self.adapter = self._build_adapter(active_policy)
            self._recompute_recommendation_unlocked()
            self._bump_version_unlocked()
            return self._serialize_state_unlocked()

    def reset(
        self,
        *,
        policy_spec: str | None = None,
        budget: int | None = None,
        seed: int | None = None,
        travel_cost: float | None = None,
    ) -> dict[str, Any]:
        """Reset capture state (and 3DGS trainer if active) and seed the initial view."""
        with self._lock:
            self._ready_hist: list[dict[str, float]] = []
            if budget is not None:
                self.budget = max(1, int(budget))
            if seed is not None:
                self.seed = int(seed)
            if travel_cost is not None:
                self.travel_cost = float(travel_cost)
            if policy_spec is not None:
                norm = self._resolve_policy_spec_unlocked(policy_spec)
                if norm != self.policy_spec:
                    self.policy_spec = norm
                    self._injected_policy = None
                    self._register_policy_spec(norm)

            active_policy = (
                self._injected_policy
                if self._injected_policy is not None
                else self._get_or_create_policy(self.policy_spec)
            )
            active_policy.reset(seed=self.seed)
            self.adapter = self._build_adapter(active_policy)

            rng = np.random.default_rng(self.seed)
            init_idx = int(rng.integers(0, self.adapter.num_candidates))
            init_pos = self.adapter.candidate_positions[init_idx].tolist()
            init_fwd = self.adapter.candidate_look_dirs[init_idx].tolist()
            init_pose = CameraPose(position=init_pos, forward=init_fwd)

            self.captured_indices = [init_idx]
            self.captured_poses = [init_pose]
            self.current_pose = init_pose
            self.total_travel_m = 0.0
            self.last_delta_psnr = 0.0

            if self._trainer is not None and self._scene is not None:
                cam_idx = int(self._scene.candidate_indices[init_idx])
                step_m = self._trainer.reset(
                    [cam_idx],
                    seed=self.seed,
                    init_steps=self._init_steps,
                )
                self.current_psnr = float(step_m.eval_psnr)
                self.current_ssim = float(step_m.eval_ssim)
                self.n_gaussians = int(step_m.n_gaussians)
                self.last_step_time_s = float(step_m.step_time_s)
                self.total_iters = int(step_m.total_iters)
            else:
                t0 = time.perf_counter()
                psnr, ssim, n_gauss = self._synthetic_metrics_unlocked()
                self.current_psnr = psnr
                self.current_ssim = ssim
                self.n_gaussians = n_gauss
                self.last_step_time_s = time.perf_counter() - t0
                self.total_iters = self._init_steps

            self.history = [
                {
                    "step": 1,
                    "candidate_index": init_idx,
                    "position": init_pos,
                    "forward": init_fwd,
                    "travel_m": 0.0,
                    "psnr": self.current_psnr,
                    "ssim": self.current_ssim,
                    "delta_psnr": 0.0,
                    "n_gaussians": self.n_gaussians,
                    "step_time_s": self.last_step_time_s,
                }
            ]
            self._recompute_recommendation_unlocked()
            self._bump_version_unlocked()
            return self._serialize_state_unlocked()

    def step(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record a captured shot (demo or live pose), update 3DGS model, and recommend next view."""
        data = payload or {}
        with self._lock:
            if len(self.captured_poses) >= self.budget:
                return self._serialize_state_unlocked()

            chosen_idx: int | None = None
            if "position" in data and "forward" in data:
                new_pos = [float(v) for v in data["position"]]
                new_fwd = [float(v) for v in data["forward"]]
                # Find nearest uncaptured candidate for 3DGS trainer if scene is active
                pos_arr = np.asarray(new_pos, dtype=np.float32)
                dists = np.linalg.norm(self.adapter.candidate_positions - pos_arr[None, :], axis=1)
                chosen_idx = int(np.argmin(dists))
            elif "candidate_index" in data and data["candidate_index"] is not None:
                cand_idx = int(data["candidate_index"])
                if not (0 <= cand_idx < self.adapter.num_candidates):
                    raise ValueError(f"candidate_index out of range: {cand_idx}")
                chosen_idx = cand_idx
                new_pos = self.adapter.candidate_positions[cand_idx].tolist()
                new_fwd = self.adapter.candidate_look_dirs[cand_idx].tolist()
            else:
                if self.recommendation is None:
                    return self._serialize_state_unlocked()
                chosen_idx = int(self.recommendation.candidate_index)
                new_pos = self.adapter.candidate_positions[chosen_idx].tolist()
                new_fwd = self.adapter.candidate_look_dirs[chosen_idx].tolist()

            prev_p = np.asarray(self.current_pose.position, dtype=np.float64)
            next_p = np.asarray(new_pos, dtype=np.float64)
            travel_m = float(np.linalg.norm(next_p - prev_p))
            self.total_travel_m += travel_m

            new_pose = CameraPose(position=new_pos, forward=new_fwd)
            self.current_pose = new_pose
            self.captured_poses.append(new_pose)
            if chosen_idx is not None and chosen_idx not in self.captured_indices:
                self.captured_indices.append(chosen_idx)

            prev_psnr = self.current_psnr
            if self._trainer is not None and self._scene is not None and chosen_idx is not None:
                cam_idx = int(self._scene.candidate_indices[chosen_idx])
                step_m = self._trainer.add_view_and_train(
                    cam_idx,
                    steps=self._steps_per_view,
                    evaluate=True,
                )
                self.current_psnr = float(step_m.eval_psnr)
                self.current_ssim = float(step_m.eval_ssim)
                self.n_gaussians = int(step_m.n_gaussians)
                self.last_step_time_s = float(step_m.step_time_s)
                self.total_iters = int(step_m.total_iters)
            else:
                t0 = time.perf_counter()
                psnr, ssim, n_gauss = self._synthetic_metrics_unlocked()
                self.current_psnr = psnr
                self.current_ssim = ssim
                self.n_gaussians = n_gauss
                self.last_step_time_s = time.perf_counter() - t0
                self.total_iters += self._steps_per_view

            self.last_delta_psnr = float(self.current_psnr - prev_psnr)

            self.history.append(
                {
                    "step": len(self.captured_poses),
                    "candidate_index": chosen_idx,
                    "position": new_pos,
                    "forward": new_fwd,
                    "travel_m": travel_m,
                    "psnr": self.current_psnr,
                    "ssim": self.current_ssim,
                    "delta_psnr": self.last_delta_psnr,
                    "n_gaussians": self.n_gaussians,
                    "step_time_s": self.last_step_time_s,
                }
            )
            self._recompute_recommendation_unlocked()
            self._bump_version_unlocked()
            return self._serialize_state_unlocked()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._serialize_state_unlocked()

    def get_pointcloud(self, max_points: int = _MAX_POINTCLOUD_POINTS) -> dict[str, Any]:
        """Return a subsampled normalized 3D point cloud `[[x, y, z, r, g, b], ...]`."""
        limit = max(1, min(int(max_points), _MAX_POINTCLOUD_POINTS))
        with self._lock:
            if self._pointcloud_cache is not None and self._pointcloud_cache["count"] <= limit:
                return self._pointcloud_cache

            if self._scene is not None:
                init_pts = self._scene.colmap.initial_points
                means = np.asarray(init_pts["means"], dtype=np.float32)
                color_logits = np.asarray(init_pts["color_logits"], dtype=np.float32)
                rgb = np.clip(color_logits * _SH_C0 + 0.5, 0.0, 1.0)
                norm_xyz = (means - self._scene.scene_center[None, :]) / max(
                    float(self._scene.scene_extent), 1e-6
                )
                # Filter extreme far-field SfM outliers so the 3D viewport frames the scene cleanly.
                radii = np.linalg.norm(norm_xyz, axis=1)
                inliers = radii <= 3.5
                if int(np.sum(inliers)) >= 200:
                    norm_xyz = norm_xyz[inliers]
                    rgb = rgb[inliers]

                n_avail = norm_xyz.shape[0]
                if n_avail > limit:
                    rng = np.random.default_rng(42)
                    sel = rng.choice(n_avail, size=limit, replace=False)
                    norm_xyz = norm_xyz[sel]
                    rgb = rgb[sel]

                pts = [
                    [
                        round(float(norm_xyz[i, 0]), 4),
                        round(float(norm_xyz[i, 1]), 4),
                        round(float(norm_xyz[i, 2]), 4),
                        round(float(rgb[i, 0]), 3),
                        round(float(rgb[i, 1]), 3),
                        round(float(rgb[i, 2]), 3),
                    ]
                    for i in range(norm_xyz.shape[0])
                ]
            else:
                pts = _build_synthetic_pointcloud(max_points=min(limit, 720))

            payload = {
                "scene_name": self.adapter.scene_name,
                "scene_center": [float(v) for v in self.adapter.scene_center],
                "scene_radius": float(self.adapter.scene_radius),
                "count": len(pts),
                "points": pts,
            }
            self._pointcloud_cache = payload
            return payload

    def render_witness_png(self) -> bytes:
        """Render the current 3DGS model from the fixed held-out witness camera as PNG bytes."""
        with self._lock:
            return self._render_witness_png_unlocked()

    def render_truth_png(self) -> bytes | None:
        """Return the real held-out photo (ground truth for the witness camera), if a scene is loaded."""
        with self._lock:
            if self._scene is None or self._witness_cam_idx is None:
                return None
            cache_key = (-1, "truth")
            cached = self._render_cache.get(cache_key)
            if cached is None:
                img = np.asarray(self._scene.get_target_srgb(self._witness_cam_idx))[..., :3]
                cached = _array_to_png_bytes(img)
                self._render_cache[cache_key] = cached
            return cached

    # ------------------------------------------------------------------ game

    def _player_summary_unlocked(self) -> dict[str, Any]:
        radius = max(float(self.adapter.scene_radius), 1e-6)
        travel_norm = float(self.total_travel_m) / radius
        start = self._start_psnr_unlocked()
        curve: list[int] = []
        walked = 0.0
        for item in self.history:
            walked += float(item.get("travel_m", 0.0))
            curve.append(game_score(float(item["psnr"]), walked / radius, start))
        return {
            "psnr": float(self.current_psnr),
            "ssim": float(self.current_ssim),
            "total_travel_m": float(self.total_travel_m),
            "travel_norm": travel_norm,
            "shots": len(self.captured_poses),
            "history": [dict(h) for h in self.history],
            "captured_indices": [int(h["candidate_index"]) for h in self.history],
            "start_psnr": start,
            "score_curve": curve,
            "score": game_score(self.current_psnr, travel_norm, start),
        }

    def _start_psnr_unlocked(self) -> float:
        return float(self.history[0]["psnr"]) if self.history else float(self.current_psnr)

    def _save_play_unlocked(self, match: dict[str, Any]) -> str | None:
        """Persist a finished human-vs-AI round as JSON (human demonstrations for training)."""
        if self._plays_dir is None:
            return None
        self._plays_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{match['scene_name']}_seed{match['seed']}_m{match['match_id']}.json"
        record = {
            "format": "viewfinder-human-play/v1",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "scene_path": None if self._scene_path is None else str(self._scene_path),
            "backend": self.backend,
            "steps_per_view": self._steps_per_view,
            "init_steps": self._init_steps,
            "num_candidates": int(self.adapter.num_candidates),
            **match,
        }
        path = self._plays_dir / name
        path.write_text(json.dumps(record, indent=2))
        return str(path)

    def _snapshot_splats_unlocked(self) -> bytes | None:
        """Export the trainer's current Gaussians for the 3D comparison viewer (None if unsupported)."""
        export = getattr(self._trainer, "export_gaussians", None)
        if export is None:
            return None
        try:
            records = export()
            rest_fn = getattr(self._trainer, "export_sh_rest", None)
            rest = rest_fn(int(records.shape[0])) if rest_fn is not None else None
            return pack_splats(
                records, self.adapter.scene_center, self.adapter.scene_radius, sh_rest=rest
            )
        except (RuntimeError, ValueError, KeyError, AttributeError):
            return None

    def match_splats(self, side: str) -> bytes | None:
        with self._lock:
            return self._match_splats.get(side)

    def _run_opponent(
        self, opp: str, budget: int, seed: int
    ) -> tuple[dict[str, Any], bytes, bytes | None]:
        """Play a full AI episode on the shared trainer; returns (summary, held-out render)."""
        self.reset(policy_spec=opp, budget=budget, seed=seed)
        for _ in range(budget + 1):
            if self.step({})["done"]:
                break
        with self._lock:
            summary = self._player_summary_unlocked()
            summary["hints"] = 0
            summary["policy_spec"] = self.policy_spec
            summary["policy_label"] = self._custom_policy_labels.get(
                self.policy_spec, _policy_display_label(self.policy_spec)
            )
            return summary, self._render_witness_png_unlocked(), self._snapshot_splats_unlocked()

    def start_round(
        self,
        opponent_spec: str | None = None,
        *,
        budget: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Start a game round: the AI plays the round first (its "ghost"), then the
        board resets to the same seed/first photo for the human.

        The ghost's per-photo score curve is returned so the HUD can show a live
        race; its path stays hidden until the end of the round.
        """
        with self._lock:
            opp = _normalize_policy_spec(opponent_spec) if opponent_spec else self.policy_spec
            budget = max(2, int(budget)) if budget is not None else self.budget
            seed = int(seed) if seed is not None else self.seed
            self._match = None
            self._match_pngs = {}
            self._match_splats = {}
        ghost, ghost_png, ghost_splats = self._run_opponent(opp, budget, seed)
        state = self.reset(policy_spec=opp, budget=budget, seed=seed)
        with self._lock:
            self._ghost = {"seed": seed, "budget": budget, "summary": ghost, "png": ghost_png,
                           "splats": ghost_splats}
        return {"ghost": self._public_ghost(ghost), "state": state}

    @staticmethod
    def _public_ghost(ghost: dict[str, Any]) -> dict[str, Any]:
        keep = ("policy_spec", "policy_label", "score_curve", "captured_indices", "shots")
        return {k: ghost[k] for k in keep}

    def play_match(self, opponent_spec: str | None = None, *, hints: int = 0) -> dict[str, Any]:
        """Score the human's finished round against the AI on the same seed/budget.

        If ``start_round`` already ran the AI for this seed/budget, that ghost run is
        reused and the trainer keeps the human's model. Otherwise the AI plays now
        (replacing the live episode on the shared trainer).
        """
        with self._lock:
            if len(self.captured_poses) < 1:
                raise ValueError("Nothing to compare yet: capture at least one shot first.")
            player = self._player_summary_unlocked()
            player["hints"] = max(0, int(hints))
            player["score"] -= GAME_HINT_PENALTY * player["hints"]
            player_png = self._render_witness_png_unlocked()
            player_splats = self._snapshot_splats_unlocked()
            opp = _normalize_policy_spec(opponent_spec) if opponent_spec else self.policy_spec
            budget, seed = len(self.captured_poses), self.seed
            ghost = self._ghost
            reuse = (
                ghost is not None
                and ghost["seed"] == seed
                and ghost["budget"] == budget
                and ghost["summary"]["policy_spec"] == opp
            )

        if reuse:
            opponent, opponent_png = ghost["summary"], ghost["png"]
            opponent_splats = ghost.get("splats")
        else:
            opponent, opponent_png, opponent_splats = self._run_opponent(opp, budget, seed)

        with self._lock:
            self._match_pngs = {"player": player_png, "opponent": opponent_png}
            self._match_splats = {
                k: v
                for k, v in (("player", player_splats), ("opponent", opponent_splats))
                if v
            }
            self._match_id += 1
            self._match = {
                "match_id": self._match_id,
                "scene_name": self.adapter.scene_name,
                "seed": seed,
                "budget": budget,
                "travel_pts_per_radius": GAME_TRAVEL_PTS_PER_RADIUS,
                "scene_radius": float(self.adapter.scene_radius),
                "hint_penalty": GAME_HINT_PENALTY,
                "has_splats": len(self._match_splats) == 2,
                "splat_counts": {
                    k: len(v) // (4 * SPLAT_FLOATS) for k, v in self._match_splats.items()
                },
                "player": player,
                "opponent": opponent,
                "winner": (
                    "player"
                    if player["score"] > opponent["score"]
                    else "opponent" if opponent["score"] > player["score"] else "tie"
                ),
            }
            try:
                self._match["saved_to"] = self._save_play_unlocked(self._match)
            except OSError as exc:  # never lose the round over a disk error
                self._match["saved_to"] = None
                self._match["save_error"] = str(exc)
            return {"match": self._match, "state": self._serialize_state_unlocked()}

    # ------------------------------------------------------------ HD splat ---
    def _scene_ceiling_unlocked(self) -> dict[str, float] | None:
        """Quality of a reconstruction from EVERY candidate photo (cached on disk)."""
        if self._scene is None or self._trainer is None or self.backend != "perf-gs":
            return None
        if getattr(self, "_ceiling", None) is not None:
            return self._ceiling
        from viewfinder_gs.core.recon import HD_RECIPE, reconstruct

        cache = Path("outputs/ceilings") / f"{self._scene.name}_ds{self._downsample}.json"
        key = json.dumps(HD_RECIPE, sort_keys=True)
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("recipe") == key:
                self._ceiling = data["ceiling"]
                return self._ceiling
        res = reconstruct(
            self._scene, list(self._scene.candidate_indices), device=self._trainer.device,
            slang_sessions=self._trainer.slang_sessions, **HD_RECIPE,
        )
        self._ceiling = {"psnr": res.psnr, "ssim": res.ssim, "worst": res.worst_psnr}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"recipe": key, "ceiling": self._ceiling}))
        return self._ceiling

    def readiness(self) -> dict[str, Any]:
        """'Can I stop now?' using only the photos captured so far (leave-some-out check)."""
        from viewfinder_gs.core.recon import STOP_RULE, cross_check, stop_advice

        with self._lock:
            if self._scene is None or self._trainer is None or self.backend != "perf-gs":
                raise ValueError("The stop check needs the perf-gs backend and a real scene.")
            cand = [int(h["candidate_index"]) for h in self.history]
            views = [int(self._scene.candidate_indices[i]) for i in dict.fromkeys(cand)]
            hist = getattr(self, "_ready_hist", [])
            self._ready_hist = hist
            if len(views) < 14:
                return {"done": False, "photos": len(views),
                        "reasons": ["take at least 14 photos before checking"], "rule": STOP_RULE}
            if not hist or hist[-1]["n"] != len(views):
                cv = cross_check(self._scene, views, device=self._trainer.device,
                                 slang_sessions=self._trainer.slang_sessions)
                hist.append({"n": len(views), **cv})
            advice = stop_advice(hist)
            advice.update({"photos": len(views), "rule": STOP_RULE})
            return advice

    def build_hd(self) -> dict[str, Any]:
        """Run the full final reconstruction on each side's photos of the last match.

        Replaces the quick preview renders/splats with the HD ones and labels each
        model usable or not relative to this scene's all-photos ceiling.
        """
        from viewfinder_gs.core.recon import HD_RECIPE, is_usable, reconstruct

        with self._lock:
            if self._match is None:
                raise ValueError("Finish a round first.")
            if self._scene is None or self._trainer is None or self.backend != "perf-gs":
                raise ValueError("HD splats need the perf-gs backend and a real scene.")
            ceiling = self._scene_ceiling_unlocked()
            out: dict[str, Any] = {"ceiling": ceiling, "recipe": HD_RECIPE}
            for side in ("player", "opponent"):
                cand = self._match[side].get("captured_indices") or []
                views = [int(self._scene.candidate_indices[int(i)]) for i in dict.fromkeys(cand)]
                if not views:
                    continue
                res, tr = reconstruct(
                    self._scene, views, device=self._trainer.device,
                    slang_sessions=self._trainer.slang_sessions, return_trainer=True, **HD_RECIPE,
                )
                try:
                    png = _array_to_png_bytes(tr.render_view(self._witness_cam_idx))
                    records = tr.export_gaussians()
                    rest = tr.export_sh_rest(int(records.shape[0]))
                    blob = pack_splats(records, self.adapter.scene_center, self.adapter.scene_radius,
                                       sh_rest=rest)
                finally:
                    tr.close()
                verdict = is_usable(res, ceiling)
                out[side] = {
                    "photos": len(views), "psnr": round(res.psnr, 2), "ssim": round(res.ssim, 3),
                    "worst_psnr": round(res.worst_psnr, 2), "seconds": round(res.seconds, 1),
                    "usable": verdict["usable"], "quality_pct": verdict["quality_pct"],
                    "reasons": verdict["reasons"],
                }
                self._match_pngs[side] = png
                self._match_splats[side] = blob
            self._match_id += 1
            self._match["match_id"] = self._match_id
            self._match["hd"] = out
            self._match["has_splats"] = len(self._match_splats) == 2
            self._match["splat_counts"] = {
                k: len(v) // (4 * SPLAT_FLOATS) for k, v in self._match_splats.items()
            }
            return {"match": self._match}

    def get_match(self) -> dict[str, Any] | None:
        with self._lock:
            return self._match

    def match_png(self, side: str) -> bytes | None:
        with self._lock:
            return self._match_pngs.get(side)

    def _render_witness_png_unlocked(self) -> bytes:
        cache_key = (self._state_version, "witness")
        cached = self._render_cache.get(cache_key)
        if cached is not None:
            return cached

        if self._trainer is not None and self._witness_cam_idx is not None:
            img = self._trainer.render_view(self._witness_cam_idx)
            png_bytes = _array_to_png_bytes(img)
        else:
            png_bytes = _render_synthetic_preview_png(
                kind="witness",
                scene_name=self.adapter.scene_name,
                captured_count=len(self.captured_poses),
                budget=self.budget,
                coverage_pct=self._estimate_coverage_pct(),
                psnr=self.current_psnr,
                ssim=self.current_ssim,
                candidate_positions=self.adapter.candidate_positions,
                scene_center=self.adapter.scene_center,
                captured_indices=self.captured_indices,
                target_index=(
                    None
                    if self.recommendation is None
                    else self.recommendation.candidate_index
                ),
            )
        self._render_cache[cache_key] = png_bytes
        return png_bytes

    def render_target_png(self) -> bytes:
        """Render the current 3DGS model from the AI-recommended next camera viewpoint as PNG bytes."""
        with self._lock:
            cache_key = (self._state_version, "target")
            cached = self._render_cache.get(cache_key)
            if cached is not None:
                return cached

            if self._trainer is not None and self._scene is not None:
                if self.recommendation is not None:
                    cand_idx = int(self.recommendation.candidate_index)
                elif self.captured_indices:
                    cand_idx = int(self.captured_indices[-1])
                else:
                    cand_idx = 0
                cam_idx = int(self._scene.candidate_indices[cand_idx])
                img = self._trainer.render_view(cam_idx)
                png_bytes = _array_to_png_bytes(img)
            else:
                png_bytes = _render_synthetic_preview_png(
                    kind="target",
                    scene_name=self.adapter.scene_name,
                    captured_count=len(self.captured_poses),
                    budget=self.budget,
                    coverage_pct=self._estimate_coverage_pct(),
                    psnr=self.current_psnr,
                    ssim=self.current_ssim,
                    candidate_positions=self.adapter.candidate_positions,
                    scene_center=self.adapter.scene_center,
                    captured_indices=self.captured_indices,
                    target_index=(
                        None
                        if self.recommendation is None
                        else self.recommendation.candidate_index
                    ),
                    instruction_text=(
                        None if self.recommendation is None else self.recommendation.instruction_text
                    ),
                )
            self._render_cache[cache_key] = png_bytes
            return png_bytes

    def close(self) -> None:
        """Release any active GPU/trainer resources; idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._trainer is not None:
                try:
                    self._trainer.close()
                finally:
                    self._trainer = None

    def _estimate_coverage_pct(self) -> float:
        """Estimate horizontal angular spread across 12 azimuth sectors (0-100%)."""
        if not self.captured_poses:
            return 0.0
        center = self.adapter.scene_center
        n_bins = 12
        bins: set[int] = set()
        for pose in self.captured_poses:
            dx = pose.position[0] - float(center[0])
            dz = pose.position[2] - float(center[2])
            az = math.atan2(dz, dx)
            if az < 0:
                az += 2.0 * math.pi
            bins.add(min(n_bins - 1, int((az / (2.0 * math.pi)) * n_bins)))
        return 100.0 * (len(bins) / n_bins)

    def _witness_camera_dict(self) -> dict[str, Any]:
        if self._scene is not None and self._witness_cam_idx is not None:
            pos = self._scene.camera_centers[self._witness_cam_idx]
            fwd = self._scene.look_dirs[self._witness_cam_idx]
            cam = self._scene.get_camera(self._witness_cam_idx)
            width, height = cam.image_size
            return {
                "cam_idx": int(self._witness_cam_idx),
                "position": [float(v) for v in pos],
                "forward": [float(v) for v in fwd],
                "right": [float(v) for v in self._scene.camera_rights[self._witness_cam_idx]],
                "up": [float(v) for v in self._scene.camera_ups[self._witness_cam_idx]],
                "ndc_focal": abs(float(cam.proj_matrix[0, 0])),
                "aspect": float(width) / float(height),
            }
        # Synthetic fixed witness viewpoint
        c = self.adapter.scene_center
        r = self.adapter.scene_radius
        pos = np.array([c[0] + 0.35 * r, c[1] + 0.55 * r, c[2] + 0.95 * r], dtype=np.float64)
        fwd = c.astype(np.float64) - pos
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
        return {
            "cam_idx": -1,
            "position": [float(v) for v in pos],
            "forward": [float(v) for v in fwd],
        }

    def _serialize_state_unlocked(self) -> dict[str, Any]:
        candidates = [
            {
                "index": idx,
                "position": [float(v) for v in self.adapter.candidate_positions[idx]],
                "forward": [float(v) for v in self.adapter.candidate_look_dirs[idx]],
            }
            for idx in range(self.adapter.num_candidates)
        ]
        captured_count = len(self.captured_poses)
        done = captured_count >= self.budget or self.recommendation is None
        avail = self.available_policies
        travel_norm = float(self.total_travel_m) / max(float(self.adapter.scene_radius), 1e-6)
        travel_penalized_return = float(self.current_psnr - self.travel_cost * travel_norm)
        return {
            "scene_name": self.adapter.scene_name,
            "scene_center": [float(v) for v in self.adapter.scene_center],
            "scene_radius": float(self.adapter.scene_radius),
            "backend": self.backend,
            "init_mode": self._init_mode,
            "sh_degree": self._sh_degree,
            "has_scene": self._scene is not None,
            "scenes": list(self._scenes),
            "scene_key": None if self._scene_path is None else self._scene_path.name,
            "state_version": int(self._state_version),
            "policy_name": getattr(self.adapter.policy, "name", self.policy_spec),
            "policy_spec": self.policy_spec,
            "available_policies": avail,
            "policy_labels": {
                spec: self._custom_policy_labels.get(spec, _policy_display_label(spec))
                for spec in avail
            },
            "budget": self.budget,
            "captured_count": captured_count,
            "done": done,
            "total_travel_m": float(self.total_travel_m),
            "travel_cost": float(self.travel_cost),
            "travel_penalized_return": travel_penalized_return,
            "game_score": game_score(self.current_psnr, travel_norm, self._start_psnr_unlocked()),
            "game_rules": {
                "travel_pts_per_radius": GAME_TRAVEL_PTS_PER_RADIUS,
                "hint_penalty": GAME_HINT_PENALTY,
            },
            "coverage_pct": float(self._estimate_coverage_pct()),
            "psnr": float(self.current_psnr),
            "ssim": float(self.current_ssim),
            "delta_psnr": float(self.last_delta_psnr),
            "n_gaussians": int(self.n_gaussians),
            "step_time_s": float(self.last_step_time_s),
            "total_iters": int(self.total_iters),
            "witness_camera": self._witness_camera_dict(),
            "current_pose": self.current_pose.to_dict(),
            "captured_indices": list(self.captured_indices),
            "candidates": candidates,
            "recommendation": (
                None if self.recommendation is None else self.recommendation.to_dict()
            ),
            "history": list(self.history),
        }


class LiveCoachHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a `LiveCoachSession`."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: LiveCoachSession,
    ) -> None:
        self.session = session
        super().__init__(server_address, _LiveCoachHandler)

    def server_close(self) -> None:
        try:
            self.session.close()
        finally:
            super().server_close()


class _LiveCoachHandler(BaseHTTPRequestHandler):
    server: LiveCoachHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout/stderr clean during tests and CLI usage.
        return

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_png(self, png_bytes: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(png_bytes)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise TypeError("JSON request body must be an object.")
        return parsed

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in {"/", "/index.html"}:
            self._send_html(HUD_HTML)
        elif path == "/api/state":
            self._send_json(self.server.session.get_state())
        elif path == "/api/models":
            self._send_json(self.server.session.get_models())
        elif path == "/api/health":
            self._send_json({"status": "ok"})
        elif path == "/api/pointcloud":
            self._send_json(self.server.session.get_pointcloud())
        elif path == "/api/render/witness.png":
            self._send_png(self.server.session.render_witness_png())
        elif path == "/api/render/target.png":
            self._send_png(self.server.session.render_target_png())
        elif path == "/api/render/truth.png":
            png = self.server.session.render_truth_png()
            if png is None:
                self._send_json({"error": "No real photo (synthetic scene)."}, status=HTTPStatus.NOT_FOUND)
            else:
                self._send_png(png)
        elif path == "/api/match":
            self._send_json({"match": self.server.session.get_match()})
        elif path in {"/api/match/player.splat", "/api/match/opponent.splat"}:
            side = path.rsplit("/", 1)[1].split(".", 1)[0]
            blob = self.server.session.match_splats(side)
            if blob is None:
                self._send_json({"error": "No 3D model for this match."}, status=HTTPStatus.NOT_FOUND)
            else:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(blob)
        elif path in {"/api/match/player.png", "/api/match/opponent.png"}:
            side = path.rsplit("/", 1)[1].split(".", 1)[0]
            png = self.server.session.match_png(side)
            if png is None:
                self._send_json({"error": "No match played yet."}, status=HTTPStatus.NOT_FOUND)
            else:
                self._send_png(png)
        else:
            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json_body()
            if path == "/api/step":
                state = self.server.session.step(payload)
                self._send_json(state)
            elif path == "/api/policy":
                policy_spec = payload.get("policy")
                if not policy_spec:
                    raise ValueError("Missing required 'policy' field.")
                reset_flag = bool(payload.get("reset", False))
                state = self.server.session.switch_policy(str(policy_spec), reset=reset_flag)
                self._send_json(state)
            elif path == "/api/round":
                self._send_json(
                    self.server.session.start_round(
                        payload.get("opponent"),
                        budget=payload.get("budget"),
                        seed=payload.get("seed"),
                    )
                )
            elif path == "/api/match":
                self._send_json(
                    self.server.session.play_match(
                        payload.get("opponent"), hints=int(payload.get("hints") or 0)
                    )
                )
            elif path == "/api/scene":
                scene = payload.get("scene")
                if not scene:
                    raise ValueError("Missing required 'scene' field.")
                self._send_json(self.server.session.switch_scene(
                    str(scene), budget=payload.get("budget"), seed=payload.get("seed")))
            elif path == "/api/ready":
                self._send_json(self.server.session.readiness())
            elif path == "/api/hd":
                self._send_json(self.server.session.build_hd())
            elif path == "/api/models/refresh":
                models_payload = self.server.session.refresh_models()
                self._send_json(models_payload)
            elif path == "/api/reset":
                state = self.server.session.reset(
                    policy_spec=payload.get("policy"),
                    budget=payload.get("budget"),
                    seed=payload.get("seed"),
                    travel_cost=payload.get("travel_cost"),
                )
                self._send_json(state)
            else:
                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, TypeError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    policy_spec: str = "coverage",
    policy: BasePolicy | None = None,
    budget: int = 15,
    seed: int = 0,
    scene_path: str | Path | None = None,
    backend: str = "mock",
    checkpoints: Sequence[str] = (),
    models_dir: str | Path | None = None,
    plays_dir: str | Path | None = None,
    travel_cost: float = 0.0,
    scene_radius: float = 2.5,
    num_candidates: int = 24,
    downsample: int = 4,
    steps_per_view: int = 80,
    init_steps: int = 80,
    max_splats: int = 200_000,
    eval_subsample: int | None = 8,
    init_mode: str = "random_cloud",
    sh_degree: int = 1,
    scenes: Sequence[str | Path] = (),
) -> LiveCoachHTTPServer:
    """Create a configured `LiveCoachHTTPServer` ready to call `.serve_forever()`."""
    session = LiveCoachSession(
        policy_spec=policy_spec,
        policy=policy,
        budget=budget,
        seed=seed,
        scene_path=scene_path,
        backend=backend,
        checkpoints=checkpoints,
        models_dir=models_dir,
        plays_dir=plays_dir,
        travel_cost=travel_cost,
        scene_radius=scene_radius,
        num_candidates=num_candidates,
        downsample=downsample,
        steps_per_view=steps_per_view,
        init_steps=init_steps,
        max_splats=max_splats,
        eval_subsample=eval_subsample,
        init_mode=init_mode,
        sh_degree=sh_degree,
        scenes=scenes,
    )
    return LiveCoachHTTPServer((host, int(port)), session)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m viewfinder_gs.bridge.server",
        description="Launch the Viewfinder-GS Live Capture Coach & 3DGS Research HUD.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--scene",
        default=None,
        help="Optional COLMAP scene directory (e.g., datasets/tandt/truck; defaults to synthetic ring)",
    )
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=[],
        help="Extra COLMAP scene directories the player can switch to from the HUD",
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "perf-gs"],
        default="mock",
        help="3DGS backend: mock (fast CPU) or perf-gs (live GPU 3DGS trainer; requires --scene)",
    )
    parser.add_argument(
        "--policy",
        default="coverage",
        help=(
            "Policy spec: coverage, farthest, random, uncertainty, "
            "visual:<ckpt.pt>, attention:<ckpt.pt>, or ppo:<ckpt.zip>"
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
        help="Additional checkpoint specs/paths to register in the HUD policy switcher",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional directory of trained checkpoints (.pt/.zip) to auto-discover for the Model Zoo",
    )
    parser.add_argument(
        "--plays-dir",
        default="outputs/human_plays",
        help="Where finished game rounds are saved as JSON demonstrations "
        "(default: outputs/human_plays; 'none' disables)",
    )
    parser.add_argument("--budget", type=int, default=15, help="Photo capture budget (default: 15)")
    parser.add_argument(
        "--travel-cost",
        type=float,
        default=0.0,
        help="Travel penalty weight for travel-penalized return readout (default: 0.0)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Initial RNG seed (default: 0)")
    parser.add_argument(
        "--radius",
        type=float,
        default=2.5,
        help="Ring radius in meters when --scene is omitted (default: 2.5)",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=24,
        help="Number of candidate viewpoints when --scene is omitted (default: 24)",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=4,
        help="Scene downsample factor when --scene is provided (default: 4)",
    )
    parser.add_argument(
        "--steps-per-view",
        type=int,
        default=80,
        help="3DGS training iterations per captured view (default: 80)",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=80,
        help="Initial 3DGS training iterations on reset (default: 80)",
    )
    parser.add_argument(
        "--max-splats",
        type=int,
        default=200_000,
        help="Maximum Gaussian count for IncrementalGSTrainer (default: 200000)",
    )
    parser.add_argument(
        "--eval-subsample",
        type=int,
        default=8,
        help="Number of held-out eval views evaluated per step (default: 8)",
    )
    parser.add_argument(
        "--init-mode",
        choices=["random_cloud", "colmap"],
        default="random_cloud",
        help="3DGS initialization mode for perf-gs backend (default: random_cloud)",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=1,
        help="Spherical harmonics degree for perf-gs backend (default: 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        policy_spec=args.policy,
        budget=args.budget,
        seed=args.seed,
        scene_path=args.scene,
        backend=args.backend,
        checkpoints=args.checkpoints,
        models_dir=args.models_dir,
        plays_dir=None if args.plays_dir in {"", "none"} else args.plays_dir,
        travel_cost=args.travel_cost,
        scene_radius=args.radius,
        num_candidates=args.num_candidates,
        downsample=args.downsample,
        steps_per_view=args.steps_per_view,
        init_steps=args.init_steps,
        max_splats=args.max_splats,
        eval_subsample=args.eval_subsample,
        init_mode=args.init_mode,
        sh_degree=args.sh_degree,
        scenes=args.scenes,
    )
    host, port = server.server_address[:2]
    print(f"Viewfinder running at http://{host}:{port}")
    print(
        f"Policy: {args.policy} | Backend: {args.backend} | "
        f"Budget: {args.budget} | Scene: {args.scene or 'demo-object-ring'}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Live Coach server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
