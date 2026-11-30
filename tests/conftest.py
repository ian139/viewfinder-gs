"""Shared CPU-safe test fixtures for viewfinder-gs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from viewfinder_gs.core.scene import SceneBundle


@dataclass
class _SyntheticCamera:
    """Minimal camera object matching the attributes read by SceneBundle & visibility."""

    view_matrix: np.ndarray
    proj_matrix: np.ndarray
    image_size: tuple[int, int]


def _look_at_colmap(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    """Build a 4x4 COLMAP-convention world-to-camera matrix (+Z forward, +Y down, +X right)."""
    forward = target - eye
    forward = forward / max(float(np.linalg.norm(forward)), 1e-12)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(forward, right)
    down = down / max(float(np.linalg.norm(down)), 1e-12)

    rot = np.stack([right, down, forward], axis=0)
    t = -rot @ eye
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rot.astype(np.float32)
    view[:3, 3] = t.astype(np.float32)
    return view


def _perspective_proj(width: int, height: int, fov_x_deg: float = 60.0) -> np.ndarray:
    """Simple OpenGL-style perspective matrix mapping +Z camera coords into [-1, 1] NDC."""
    fx = 1.0 / np.tan(np.radians(fov_x_deg) * 0.5)
    fy = fx * (float(width) / max(float(height), 1.0))
    z_near = 0.01
    z_far = 100.0
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = fx
    proj[1, 1] = fy
    proj[2, 2] = z_far / (z_far - z_near)
    proj[2, 3] = -(z_far * z_near) / (z_far - z_near)
    proj[3, 2] = 1.0
    return proj


def make_synthetic_scene(
    *,
    name: str = "synthetic_ring",
    n_cameras: int = 40,
    holdout_stride: int = 8,
    width: int = 64,
    height: int = 48,
    radius: float = 3.0,
    n_points: int = 512,
    seed: int = 0,
    with_images: bool = False,
) -> SceneBundle:
    """Build a self-contained in-memory `SceneBundle` with zero disk I/O or `perf-gs` dependency."""
    rng = np.random.default_rng(seed)
    center = np.zeros(3, dtype=np.float64)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    proj = _perspective_proj(width, height)

    images_entries = []
    centers = np.zeros((n_cameras, 3), dtype=np.float32)
    look_dirs = np.zeros((n_cameras, 3), dtype=np.float32)
    rights = np.zeros((n_cameras, 3), dtype=np.float32)
    ups = np.zeros((n_cameras, 3), dtype=np.float32)

    for i in range(n_cameras):
        az = 2.0 * np.pi * (i / float(n_cameras))
        el = np.radians(15.0 + 20.0 * (i % 3) / 2.0)
        eye = np.array(
            [
                radius * np.cos(el) * np.cos(az),
                radius * np.sin(el),
                radius * np.cos(el) * np.sin(az),
            ],
            dtype=np.float64,
        )
        view = _look_at_colmap(eye, center, world_up)
        rot = view[:3, :3].astype(np.float64)
        centers[i] = eye.astype(np.float32)
        rights[i] = rot[0].astype(np.float32)
        ups[i] = (-rot[1]).astype(np.float32)
        look_dirs[i] = rot[2].astype(np.float32)
        cam = _SyntheticCamera(view_matrix=view, proj_matrix=proj, image_size=(width, height))
        images_entries.append(SimpleNamespace(camera=cam, image_name=f"frame_{i:04d}.png"))

    pts = rng.normal(size=(n_points, 3)).astype(np.float32)
    pts /= np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-6)
    pts *= np.float32(0.4 * radius)
    initial_points = {
        "means": pts,
        "colors": rng.uniform(0.1, 0.9, size=(n_points, 3)).astype(np.float32),
        "opacities": np.full((n_points,), 0.5, dtype=np.float32),
    }
    colmap = SimpleNamespace(
        images=images_entries,
        initial_points=initial_points,
        scene_extent=float(radius * 1.1),
        downsample=4,
    )

    eval_indices = tuple(i for i in range(n_cameras) if i % holdout_stride == 0)
    candidate_indices = tuple(i for i in range(n_cameras) if i % holdout_stride != 0)

    scene_center = centers.mean(axis=0).astype(np.float32)
    scene_extent = max(float(radius * 1.1), 1e-6)
    normalized_positions = ((centers - scene_center) / scene_extent).astype(np.float32)

    diff = centers[:, None, :].astype(np.float64) - centers[None, :, :].astype(np.float64)
    pairwise_distances = np.linalg.norm(diff, axis=-1).astype(np.float32)
    np.fill_diagonal(pairwise_distances, 0.0)
    pairwise_normalized_distances = (pairwise_distances / scene_extent).astype(np.float32)

    look_f64 = look_dirs.astype(np.float64)
    cos_mat = np.clip(look_f64 @ look_f64.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, 1.0)
    pairwise_look_cosines = cos_mat.astype(np.float32)
    pairwise_view_angles = np.arccos(cos_mat).astype(np.float32)
    np.fill_diagonal(pairwise_view_angles, 0.0)

    targets_srgb: list[np.ndarray] = []
    if with_images:
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, height, dtype=np.float32),
            np.linspace(0.0, 1.0, width, dtype=np.float32),
            indexing="ij",
        )
        for i in range(n_cameras):
            phase = float(i) / max(n_cameras, 1)
            img = np.stack(
                [
                    np.clip(0.2 + 0.6 * xx + 0.2 * phase, 0.0, 1.0),
                    np.clip(0.2 + 0.6 * yy, 0.0, 1.0),
                    np.full_like(xx, 0.35 + 0.3 * phase),
                ],
                axis=-1,
            ).astype(np.float32)
            targets_srgb.append(img)

    return SceneBundle(
        scene_dir=Path(f"/virtual/{name}"),
        name=name,
        colmap=colmap,  # type: ignore[arg-type]
        targets_srgb=targets_srgb,
        width=width,
        height=height,
        downsample=4,
        holdout_stride=holdout_stride,
        n_cameras=n_cameras,
        candidate_indices=candidate_indices,
        eval_indices=eval_indices,
        camera_centers=centers,
        normalized_positions=normalized_positions,
        look_dirs=look_dirs,
        camera_rights=rights,
        camera_ups=ups,
        scene_center=scene_center,
        scene_extent=scene_extent,
        pairwise_distances=pairwise_distances,
        pairwise_normalized_distances=pairwise_normalized_distances,
        pairwise_view_angles=pairwise_view_angles,
        pairwise_look_cosines=pairwise_look_cosines,
        morton_min=pts.min(axis=0).astype(np.float32),
        morton_max=pts.max(axis=0).astype(np.float32),
        initial_gaussian_count=n_points,
        image_names=tuple(e.image_name for e in images_entries),
    )


@pytest.fixture(scope="module")
def synthetic_scene() -> SceneBundle:
    """Module-scoped CPU-only synthetic SceneBundle (40 cameras: 35 candidates, 5 eval)."""
    return make_synthetic_scene(name="synthetic_ring", n_cameras=40, seed=0, with_images=False)
