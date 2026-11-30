"""SceneBundle: one-time COLMAP + target image loader with precomputed camera geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from trainer.data.colmap import ColmapDataset
    from trainer.data.dataset import Camera


def _extract_camera_geometry(
    colmap: ColmapDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centers, look_dirs, rights, ups)`` each of shape ``(N, 3)`` float32.

    In COLMAP / perf-gs view matrices (``p_cam = R @ p_world + t``):
      - camera center: ``C = -R.T @ t``
      - camera +X (right): ``R[0, :]``
      - camera +Y (down in image): ``R[1, :]`` -> image-up is ``-R[1, :]``
      - camera +Z (forward / look-at): ``R[2, :]``
    """
    n = len(colmap.images)
    centers = np.zeros((n, 3), dtype=np.float32)
    look_dirs = np.zeros((n, 3), dtype=np.float32)
    rights = np.zeros((n, 3), dtype=np.float32)
    ups = np.zeros((n, 3), dtype=np.float32)

    for i, entry in enumerate(colmap.images):
        view = entry.camera.view_matrix.astype(np.float64)
        rot = view[:3, :3]
        trans = view[:3, 3]
        center = -rot.T @ trans
        right = rot[0, :]
        up = -rot[1, :]
        forward = rot[2, :]

        centers[i] = center.astype(np.float32)
        rights[i] = (right / max(float(np.linalg.norm(right)), 1e-12)).astype(np.float32)
        ups[i] = (up / max(float(np.linalg.norm(up)), 1e-12)).astype(np.float32)
        look_dirs[i] = (forward / max(float(np.linalg.norm(forward)), 1e-12)).astype(np.float32)

    return centers, look_dirs, rights, ups


def _holdout_split(n_cameras: int, holdout_stride: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(candidate_indices, eval_indices)`` matching 3DGS llffhold convention."""
    if holdout_stride <= 1 or n_cameras < 2:
        all_idx = tuple(range(n_cameras))
        return all_idx, all_idx
    eval_indices = tuple(i for i in range(n_cameras) if i % holdout_stride == 0)
    candidate_indices = tuple(i for i in range(n_cameras) if i % holdout_stride != 0)
    return candidate_indices, eval_indices


@dataclass(frozen=True)
class SceneBundle:
    """Immutable in-RAM scene representation shared across RL episodes.

    Images and geometric features are loaded/computed once so episode resets
    never touch disk.
    """

    scene_dir: Path
    name: str
    colmap: ColmapDataset
    targets_srgb: list[np.ndarray]
    width: int
    height: int
    downsample: int
    holdout_stride: int
    n_cameras: int
    candidate_indices: tuple[int, ...]
    eval_indices: tuple[int, ...]
    camera_centers: np.ndarray
    normalized_positions: np.ndarray
    look_dirs: np.ndarray
    camera_rights: np.ndarray
    camera_ups: np.ndarray
    scene_center: np.ndarray
    scene_extent: float
    pairwise_distances: np.ndarray
    pairwise_normalized_distances: np.ndarray
    pairwise_view_angles: np.ndarray
    pairwise_look_cosines: np.ndarray
    morton_min: np.ndarray
    morton_max: np.ndarray
    initial_gaussian_count: int
    image_names: tuple[str, ...]

    @classmethod
    def load(
        cls,
        scene_dir: str | Path,
        *,
        downsample: int = 4,
        holdout_stride: int = 8,
        width: int | None = None,
        height: int | None = None,
        init_opacity: float = 0.1,
        load_images: bool = True,
    ) -> SceneBundle:
        """Load COLMAP reconstruction + target images once into host RAM."""
        try:
            from trainer.backend.densify.morton import morton_bounds
            from trainer.data.colmap import load_colmap
            from trainer.data.targets import TargetDataset
        except ImportError as exc:
            raise ImportError(
                "Loading COLMAP scenes requires electronicarts/perf-gs (`trainer` package). "
                "Install it via scripts/setup.sh or `pip install -e third_party/perf-gs`."
            ) from exc

        path = Path(scene_dir)
        colmap = load_colmap(
            path,
            width=width,
            height=height,
            downsample=downsample,
            init_opacity=init_opacity,
        )
        n_cameras = len(colmap.images)
        if n_cameras == 0:
            raise ValueError(f"Scene at {path} contains no cameras.")

        img_w, img_h = colmap.images[0].camera.image_size
        candidate_indices, eval_indices = _holdout_split(n_cameras, holdout_stride)

        if load_images:
            target_dataset = TargetDataset(
                scene=colmap,
                width=img_w,
                height=img_h,
                use_alpha=False,
            )
            targets_srgb = [np.ascontiguousarray(img[..., :3], dtype=np.float32) for img in target_dataset.srgb]
        else:
            targets_srgb = []

        centers, look_dirs, rights, ups = _extract_camera_geometry(colmap)
        scene_center = centers.mean(axis=0).astype(np.float32)
        scene_extent = max(float(colmap.scene_extent), 1e-6)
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

        means = colmap.initial_points["means"]
        initial_gaussian_count = int(means.shape[0])
        if initial_gaussian_count > 0:
            morton_min, morton_max = morton_bounds(means)
        else:
            morton_min = (scene_center - scene_extent).astype(np.float32)
            morton_max = (scene_center + scene_extent).astype(np.float32)

        image_names = tuple(entry.image_name for entry in colmap.images)

        return cls(
            scene_dir=path,
            name=path.name,
            colmap=colmap,
            targets_srgb=targets_srgb,
            width=img_w,
            height=img_h,
            downsample=int(colmap.downsample),
            holdout_stride=int(holdout_stride),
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
            morton_min=morton_min,
            morton_max=morton_max,
            initial_gaussian_count=initial_gaussian_count,
            image_names=image_names,
        )

    @property
    def n_candidates(self) -> int:
        return len(self.candidate_indices)

    @property
    def n_eval(self) -> int:
        return len(self.eval_indices)

    @property
    def candidate_positions(self) -> np.ndarray:
        return self.camera_centers[list(self.candidate_indices)]

    @property
    def candidate_normalized_positions(self) -> np.ndarray:
        return self.normalized_positions[list(self.candidate_indices)]

    @property
    def candidate_look_dirs(self) -> np.ndarray:
        return self.look_dirs[list(self.candidate_indices)]

    def get_camera(self, cam_idx: int) -> Camera:
        return self.colmap.images[cam_idx].camera

    def get_target_srgb(self, cam_idx: int) -> np.ndarray:
        if not self.targets_srgb:
            raise RuntimeError("Target images were not loaded (load_images=False).")
        return self.targets_srgb[cam_idx]

    def initial_points_copy(self) -> dict[str, np.ndarray]:
        """Return a fresh copy of the initial sparse point cloud arrays."""
        return {k: v.copy() for k, v in self.colmap.initial_points.items()}
