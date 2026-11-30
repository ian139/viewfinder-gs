"""Live capture coaching adapter wrapping any `BasePolicy` for phone/browser guidance."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from viewfinder_gs.env.baselines import BasePolicy
from viewfinder_gs.env.features import (
    build_global_state,
    build_observation,
    compute_candidate_features,
)

if TYPE_CHECKING:
    from viewfinder_gs.core.scene import SceneBundle


def _normalize(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        if fallback is not None:
            return np.asarray(fallback, dtype=np.float64).reshape(3)
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return arr / norm


def _parse_pose(
    pose: CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(pose, CameraPose):
        return (
            np.asarray(pose.position, dtype=np.float64).reshape(3),
            _normalize(np.asarray(pose.forward, dtype=np.float64)),
        )
    if isinstance(pose, dict):
        pos = np.asarray(pose["position"], dtype=np.float64).reshape(3)
        fwd = _normalize(np.asarray(pose["forward"], dtype=np.float64))
        return pos, fwd
    if isinstance(pose, (tuple, list)) and len(pose) == 2:
        pos = np.asarray(pose[0], dtype=np.float64).reshape(3)
        fwd = _normalize(np.asarray(pose[1], dtype=np.float64))
        return pos, fwd
    raise TypeError(
        f"Expected CameraPose, (position, forward) tuple, or dict; got {type(pose).__name__}"
    )


@dataclass(frozen=True)
class CameraPose:
    """3D camera position and unit viewing direction."""

    position: list[float]
    forward: list[float]

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "position": [float(v) for v in self.position],
            "forward": [float(v) for v in self.forward],
        }


@dataclass(frozen=True)
class CoachingInstruction:
    """Human-readable and numeric guidance from current camera pose to next best view."""

    target_position: list[float]
    target_look_at: list[float]
    delta_right_m: float
    delta_up_m: float
    delta_forward_m: float
    yaw_deg: float
    pitch_deg: float
    instruction_text: str
    progress_text: str
    candidate_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_position": [float(v) for v in self.target_position],
            "target_look_at": [float(v) for v in self.target_look_at],
            "delta_right_m": float(self.delta_right_m),
            "delta_up_m": float(self.delta_up_m),
            "delta_forward_m": float(self.delta_forward_m),
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "instruction_text": self.instruction_text,
            "progress_text": self.progress_text,
            "candidate_index": int(self.candidate_index),
        }


def generate_candidate_ring(
    scene_center: Sequence[float] = (0.0, 0.0, 0.0),
    scene_radius: float = 2.5,
    *,
    num_candidates: int = 24,
    elevations_deg: Sequence[float] = (15.0, 40.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a multi-ring hemisphere of candidate viewpoints looking at ``scene_center``.

    Uses a right-handed Y-up coordinate frame where X is right, Y is up, and Z is depth.
    Returns ``(positions, look_dirs)`` each of shape ``(num_candidates, 3)`` float32.
    """
    if num_candidates <= 0:
        raise ValueError("num_candidates must be positive.")
    center = np.asarray(scene_center, dtype=np.float64).reshape(3)
    radius = float(max(scene_radius, 1e-3))
    elevs = list(elevations_deg) if elevations_deg else [20.0]
    n_rings = len(elevs)

    base_per_ring = num_candidates // n_rings
    remainder = num_candidates % n_rings

    positions: list[np.ndarray] = []
    look_dirs: list[np.ndarray] = []

    for ring_idx, elev_deg in enumerate(elevs):
        count = base_per_ring + (1 if ring_idx < remainder else 0)
        if count == 0:
            continue
        elev_rad = math.radians(float(elev_deg))
        horiz_r = radius * math.cos(elev_rad)
        y = center[1] + radius * math.sin(elev_rad)
        # Stagger upper rings by half an azimuth step for better angular coverage
        phase = (math.pi / count) if (ring_idx % 2 == 1) else 0.0
        for i in range(count):
            az = phase + (2.0 * math.pi * i) / count
            pos = np.array(
                [
                    center[0] + horiz_r * math.cos(az),
                    y,
                    center[2] + horiz_r * math.sin(az),
                ],
                dtype=np.float64,
            )
            look = _normalize(center - pos)
            positions.append(pos)
            look_dirs.append(look)

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(look_dirs, dtype=np.float32),
    )


def compute_coaching_deltas(
    current_pos: Sequence[float],
    current_forward: Sequence[float],
    target_pos: Sequence[float],
    target_look_dir: Sequence[float],
    world_up: Sequence[float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, float, float, float]:
    """Compute camera-relative translation (m) and rotation (deg) to reach the target view.

    Returns ``(delta_right_m, delta_up_m, delta_forward_m, yaw_deg, pitch_deg)``:
    - ``delta_right_m > 0``: move right; ``< 0``: move left
    - ``delta_up_m > 0``: move up; ``< 0``: move down
    - ``delta_forward_m > 0``: move forward; ``< 0``: move back
    - ``yaw_deg > 0``: turn right; ``< 0``: turn left
    - ``pitch_deg > 0``: tilt up; ``< 0``: tilt down
    """
    cur_p = np.asarray(current_pos, dtype=np.float64).reshape(3)
    tgt_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
    up = _normalize(np.asarray(world_up, dtype=np.float64), np.array([0.0, 1.0, 0.0]))
    cur_fwd = _normalize(np.asarray(current_forward, dtype=np.float64))
    tgt_fwd = _normalize(np.asarray(target_look_dir, dtype=np.float64))

    # Build gravity-aligned horizontal forward & right basis from current viewing direction.
    horiz_fwd = cur_fwd - float(np.dot(cur_fwd, up)) * up
    if float(np.linalg.norm(horiz_fwd)) < 1e-6:
        # Degenerate straight-up/down view: pick an arbitrary horizontal axis orthogonal to up.
        ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        horiz_fwd = _normalize(np.cross(up, ref))
    else:
        horiz_fwd = _normalize(horiz_fwd)

    right = _normalize(np.cross(horiz_fwd, up))

    delta = tgt_p - cur_p
    delta_right_m = float(np.dot(delta, right))
    delta_up_m = float(np.dot(delta, up))
    delta_forward_m = float(np.dot(delta, horiz_fwd))

    # Signed horizontal yaw from current heading to target heading (+ = turn right, - = turn left)
    tgt_right = float(np.dot(tgt_fwd, right))
    tgt_horiz_fwd = float(np.dot(tgt_fwd, horiz_fwd))
    yaw_deg = math.degrees(math.atan2(tgt_right, tgt_horiz_fwd))

    # Pitch delta (+ = tilt up, - = tilt down)
    cur_pitch = math.degrees(math.asin(float(np.clip(np.dot(cur_fwd, up), -1.0, 1.0))))
    tgt_pitch = math.degrees(math.asin(float(np.clip(np.dot(tgt_fwd, up), -1.0, 1.0))))
    pitch_deg = tgt_pitch - cur_pitch

    return delta_right_m, delta_up_m, delta_forward_m, yaw_deg, pitch_deg


def format_coaching_text(
    delta_right_m: float,
    delta_up_m: float,
    delta_forward_m: float,
    yaw_deg: float,
    pitch_deg: float,
    *,
    next_shot: int,
    budget: int,
    move_threshold_m: float = 0.05,
    angle_threshold_deg: float = 3.0,
) -> tuple[str, str]:
    """Format crisp human coaching text and a short progress badge string."""
    move_parts: list[str] = []
    if abs(delta_right_m) >= move_threshold_m:
        side = "right" if delta_right_m > 0 else "left"
        move_parts.append(f"{abs(delta_right_m):.1f}m {side}")
    if abs(delta_forward_m) >= move_threshold_m:
        fb = "forward" if delta_forward_m > 0 else "back"
        move_parts.append(f"{abs(delta_forward_m):.1f}m {fb}")
    if abs(delta_up_m) >= move_threshold_m:
        ud = "up" if delta_up_m > 0 else "down"
        move_parts.append(f"{abs(delta_up_m):.1f}m {ud}")

    rot_parts: list[str] = []
    if abs(yaw_deg) >= angle_threshold_deg:
        turn_dir = "right" if yaw_deg > 0 else "left"
        rot_parts.append(f"turn {turn_dir} {abs(yaw_deg):.0f}°")
    if abs(pitch_deg) >= angle_threshold_deg:
        tilt_dir = "up" if pitch_deg > 0 else "down"
        rot_parts.append(f"tilt {tilt_dir} {abs(pitch_deg):.0f}°")

    clauses: list[str] = []
    if move_parts:
        clauses.append("Move " + ", ".join(move_parts))
    if rot_parts:
        if clauses:
            clauses.append(", ".join(rot_parts))
        else:
            first = rot_parts[0][0].upper() + rot_parts[0][1:]
            clauses.append(", ".join([first, *rot_parts[1:]]))

    action_text = ", ".join(clauses) if clauses else "Hold steady"
    progress_text = f"Photo {next_shot}/{budget}"
    instruction_text = f"{action_text} — capture photo {next_shot}/{budget}"
    return instruction_text, progress_text


def _policy_expected_feature_dim(policy: Any) -> int | None:
    """Inspect a policy for an explicit expected per-candidate feature dimension."""
    for attr in ("candidate_feature_dim", "feature_dim", "in_features", "feat_dim"):
        val = getattr(policy, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    model = getattr(policy, "model", None)
    if model is not None:
        val = getattr(model, "feat_dim", None)
        if isinstance(val, int) and val > 0:
            return val
    if bool(getattr(policy, "include_recon_features", False)):
        return 14
    return None


def _attach_visual_probe(obs: dict[str, np.ndarray], visual_probe: Any) -> None:
    """Attach optional `VisualProbeResult` (or mapping) arrays to an observation dict."""
    if visual_probe is None:
        return
    if isinstance(visual_probe, dict):
        for key in ("probe_indices", "probe_images", "probe_stats", "probe_mask"):
            if key in visual_probe and visual_probe[key] is not None:
                obs[key] = np.asarray(visual_probe[key])
    else:
        for key in ("probe_indices", "probe_images", "probe_stats", "probe_mask"):
            val = getattr(visual_probe, key, None)
            if val is not None:
                obs[key] = np.asarray(val)


class LiveAdapter:
    """Adapts any `BasePolicy` (heuristic, `MaskablePPO`, or `AttentionPointerPolicy`) for live capture coaching.

    Given the user's current camera pose and previously captured poses, builds the
    exact observation dict expected by `BasePolicy`, queries `select_action(obs, mask)`,
    and translates the chosen target viewpoint into actionable movement/turn coaching.
    """

    def __init__(
        self,
        policy: BasePolicy,
        *,
        scene_center: Sequence[float] = (0.0, 0.0, 0.0),
        scene_radius: float = 2.5,
        budget: int = 15,
        candidate_positions: np.ndarray | None = None,
        candidate_look_dirs: np.ndarray | None = None,
        num_candidates: int = 24,
        elevations_deg: Sequence[float] = (15.0, 40.0),
        world_up: Sequence[float] = (0.0, 1.0, 0.0),
        max_splats: int = 250_000,
        scene_name: str = "object-ring",
        include_recon_features: bool | None = None,
    ) -> None:
        self.policy = policy
        self.scene_center = np.asarray(scene_center, dtype=np.float32).reshape(3)
        self.scene_radius = float(max(scene_radius, 1e-4))
        self.budget = int(budget)
        self.world_up = _normalize(np.asarray(world_up, dtype=np.float64)).astype(np.float32)
        self.max_splats = int(max_splats)
        self.scene_name = str(scene_name)
        self.include_recon_features = include_recon_features

        if candidate_positions is None:
            pos, dirs = generate_candidate_ring(
                self.scene_center,
                self.scene_radius,
                num_candidates=num_candidates,
                elevations_deg=elevations_deg,
            )
            self.candidate_positions = pos
            self.candidate_look_dirs = dirs
        else:
            self.candidate_positions = np.asarray(candidate_positions, dtype=np.float32).reshape(
                -1, 3
            )
            if candidate_look_dirs is None:
                raw_dirs = self.scene_center[None, :] - self.candidate_positions
                norms = np.maximum(np.linalg.norm(raw_dirs, axis=1, keepdims=True), 1e-8)
                self.candidate_look_dirs = (raw_dirs / norms).astype(np.float32)
            else:
                raw_dirs = np.asarray(candidate_look_dirs, dtype=np.float32).reshape(-1, 3)
                norms = np.maximum(np.linalg.norm(raw_dirs, axis=1, keepdims=True), 1e-8)
                self.candidate_look_dirs = (raw_dirs / norms).astype(np.float32)

        if self.candidate_positions.shape[0] != self.candidate_look_dirs.shape[0]:
            raise ValueError("candidate_positions and candidate_look_dirs must have same length.")

        self.normalized_positions = (
            (self.candidate_positions - self.scene_center[None, :]) / self.scene_radius
        ).astype(np.float32)

    @classmethod
    def from_scene(
        cls,
        policy: BasePolicy,
        scene: SceneBundle,
        *,
        budget: int = 15,
        world_up: Sequence[float] = (0.0, 1.0, 0.0),
        max_splats: int = 250_000,
        include_recon_features: bool | None = None,
    ) -> LiveAdapter:
        """Create a LiveAdapter backed by a real COLMAP `SceneBundle`."""
        return cls(
            policy=policy,
            scene_center=scene.scene_center,
            scene_radius=float(scene.scene_extent),
            budget=budget,
            candidate_positions=scene.candidate_positions,
            candidate_look_dirs=scene.candidate_look_dirs,
            world_up=world_up,
            max_splats=max_splats,
            scene_name=scene.name,
            include_recon_features=include_recon_features,
        )

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_positions.shape[0])

    def build_captured_mask(
        self,
        captured_poses: Sequence[CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any]] = (),
        captured_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return a bool mask of shape ``(N,)`` where ``True`` means already captured."""
        mask = np.zeros(self.num_candidates, dtype=bool)
        if captured_indices is not None:
            for idx in captured_indices:
                if 0 <= int(idx) < self.num_candidates:
                    mask[int(idx)] = True

        # Snap continuous captured poses to their nearest candidate without double-masking
        for pose in captured_poses:
            pos, _ = _parse_pose(pose)
            dists = np.linalg.norm(self.candidate_positions - pos[None, :], axis=1)
            nearest = int(np.argmin(dists))
            mask[nearest] = True
        return mask

    def build_observation(
        self,
        current_pose: CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any],
        captured_poses: Sequence[CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any]] = (),
        *,
        captured_indices: Sequence[int] | None = None,
        current_psnr: float = 20.0,
        current_ssim: float = 0.75,
        last_delta_psnr: float = 0.0,
        n_gaussians: int = 0,
        cumulative_travel_m: float = 0.0,
        recon_features: np.ndarray | None = None,
        visual_probe: Any | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Build the exact `(obs, action_mask)` expected by `BasePolicy`."""
        cur_pos, _ = _parse_pose(current_pose)
        captured_mask = self.build_captured_mask(captured_poses, captured_indices)
        action_mask = ~captured_mask

        parsed_cap_pos: list[np.ndarray] = []
        parsed_cap_dirs: list[np.ndarray] = []
        for pose in captured_poses:
            p, d = _parse_pose(pose)
            parsed_cap_pos.append((p - self.scene_center) / self.scene_radius)
            parsed_cap_dirs.append(d)

        if captured_indices is not None and not parsed_cap_pos:
            valid_idx = [int(i) for i in captured_indices if 0 <= int(i) < self.num_candidates]
            if valid_idx:
                cap_pos_norm = self.normalized_positions[valid_idx]
                cap_dirs = self.candidate_look_dirs[valid_idx]
            else:
                cap_pos_norm = np.zeros((0, 3), dtype=np.float32)
                cap_dirs = np.zeros((0, 3), dtype=np.float32)
        elif parsed_cap_pos:
            cap_pos_norm = np.asarray(parsed_cap_pos, dtype=np.float32)
            cap_dirs = np.asarray(parsed_cap_dirs, dtype=np.float32)
        else:
            cap_pos_norm = np.zeros((0, 3), dtype=np.float32)
            cap_dirs = np.zeros((0, 3), dtype=np.float32)

        last_pos_norm = ((cur_pos - self.scene_center) / self.scene_radius).astype(np.float32)
        candidate_features = compute_candidate_features(
            self.normalized_positions,
            self.candidate_look_dirs,
            captured_mask,
            captured_positions_norm=cap_pos_norm,
            captured_look_dirs=cap_dirs,
            last_position_norm=last_pos_norm,
        )

        expected_dim = _policy_expected_feature_dim(self.policy)
        want_recon = (
            self.include_recon_features
            if self.include_recon_features is not None
            else (
                (expected_dim is not None and expected_dim > candidate_features.shape[1])
                or (recon_features is not None and expected_dim is None)
            )
        )
        if want_recon:
            if recon_features is not None:
                rf = np.asarray(recon_features, dtype=np.float32)
                if rf.shape[0] == self.num_candidates:
                    candidate_features = np.concatenate([candidate_features, rf], axis=1)
            target_dim = expected_dim if (expected_dim is not None and expected_dim > 10) else 14
            if candidate_features.shape[1] < target_dim:
                pad = np.zeros(
                    (self.num_candidates, target_dim - candidate_features.shape[1]),
                    dtype=np.float32,
                )
                candidate_features = np.concatenate([candidate_features, pad], axis=1)
            elif candidate_features.shape[1] > target_dim:
                candidate_features = candidate_features[:, :target_dim]

        step_count = max(len(captured_poses), int(np.sum(captured_mask)))
        global_state = build_global_state(
            step_count=step_count,
            budget=self.budget,
            current_psnr=current_psnr,
            current_ssim=current_ssim,
            last_delta_psnr=last_delta_psnr,
            n_gaussians=n_gaussians,
            max_splats=self.max_splats,
            cumulative_travel_norm=float(cumulative_travel_m) / self.scene_radius,
        )
        obs = build_observation(
            candidate_features=candidate_features,
            global_state=global_state,
            action_mask=action_mask,
        )
        _attach_visual_probe(obs, visual_probe)
        return obs, action_mask

    def recommend_next_view(
        self,
        current_pose: CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any],
        captured_poses: Sequence[CameraPose | tuple[Sequence[float], Sequence[float]] | dict[str, Any]] = (),
        *,
        captured_indices: Sequence[int] | None = None,
        current_psnr: float = 20.0,
        current_ssim: float = 0.75,
        last_delta_psnr: float = 0.0,
        n_gaussians: int = 0,
        cumulative_travel_m: float = 0.0,
        recon_features: np.ndarray | None = None,
        visual_probe: Any | None = None,
    ) -> CoachingInstruction | None:
        """Query the wrapped policy and return a human-readable `CoachingInstruction`.

        Returns ``None`` when the capture budget is reached or no uncaptured
        candidates remain.
        """
        cur_pos, cur_fwd = _parse_pose(current_pose)
        obs, action_mask = self.build_observation(
            current_pose,
            captured_poses,
            captured_indices=captured_indices,
            current_psnr=current_psnr,
            current_ssim=current_ssim,
            last_delta_psnr=last_delta_psnr,
            n_gaussians=n_gaussians,
            cumulative_travel_m=cumulative_travel_m,
            recon_features=recon_features,
            visual_probe=visual_probe,
        )

        captured_count = max(
            len(captured_poses),
            len(captured_indices) if captured_indices is not None else 0,
        )
        if captured_count >= self.budget or not np.any(action_mask):
            return None

        cand_idx = int(self.policy.select_action(obs, action_mask))
        target_pos = self.candidate_positions[cand_idx].astype(np.float64)
        target_dir = self.candidate_look_dirs[cand_idx].astype(np.float64)
        # Look-at point at scene distance along target viewing ray
        dist_to_center = float(np.linalg.norm(self.scene_center - target_pos))
        target_look_at = target_pos + target_dir * max(dist_to_center, 1.0)

        delta_right, delta_up, delta_fwd, yaw_deg, pitch_deg = compute_coaching_deltas(
            cur_pos,
            cur_fwd,
            target_pos,
            target_dir,
            world_up=self.world_up,
        )

        next_shot = captured_count + 1
        instruction_text, progress_text = format_coaching_text(
            delta_right,
            delta_up,
            delta_fwd,
            yaw_deg,
            pitch_deg,
            next_shot=next_shot,
            budget=self.budget,
        )

        return CoachingInstruction(
            target_position=[float(v) for v in target_pos],
            target_look_at=[float(v) for v in target_look_at],
            delta_right_m=float(delta_right),
            delta_up_m=float(delta_up),
            delta_forward_m=float(delta_fwd),
            yaw_deg=float(yaw_deg),
            pitch_deg=float(pitch_deg),
            instruction_text=instruction_text,
            progress_text=progress_text,
            candidate_index=cand_idx,
        )
