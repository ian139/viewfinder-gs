"""Episode recording and JSON serialization for Viewfinder-GS Arena runs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StepRecord:
    """Single step in an active view planning episode."""

    step: int
    chosen_cam_idx: int
    camera_pos: list[float]
    psnr: float
    ssim: float
    delta_psnr: float
    travel_dist: float
    n_gaussians: int
    step_time_s: float
    action_idx: int | None = None
    reward: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "chosen_cam_idx": int(self.chosen_cam_idx),
            "camera_pos": [float(v) for v in self.camera_pos],
            "psnr": float(self.psnr),
            "ssim": float(self.ssim),
            "delta_psnr": float(self.delta_psnr),
            "travel_dist": float(self.travel_dist),
            "n_gaussians": int(self.n_gaussians),
            "step_time_s": float(self.step_time_s),
            "action_idx": None if self.action_idx is None else int(self.action_idx),
            "reward": float(self.reward),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepRecord:
        action_raw = data.get("action_idx")
        return cls(
            step=int(data["step"]),
            chosen_cam_idx=int(data["chosen_cam_idx"]),
            camera_pos=[float(v) for v in data["camera_pos"]],
            psnr=float(data["psnr"]),
            ssim=float(data["ssim"]),
            delta_psnr=float(data["delta_psnr"]),
            travel_dist=float(data["travel_dist"]),
            n_gaussians=int(data["n_gaussians"]),
            step_time_s=float(data["step_time_s"]),
            action_idx=None if action_raw is None else int(action_raw),
            reward=float(data.get("reward", 0.0)),
        )


def compute_episode_summary(steps: Sequence[StepRecord]) -> dict[str, float]:
    """Compute aggregate metrics from an ordered list of episode steps.

    ``psnr_auc`` is the normalized trapezoidal area under the PSNR curve across
    the episode (on the same dB scale as PSNR, rewarding fast early quality).
    """
    if not steps:
        return {
            "initial_psnr": 0.0,
            "final_psnr": 0.0,
            "psnr_auc": 0.0,
            "final_ssim": 0.0,
            "total_delta_psnr": 0.0,
            "total_travel": 0.0,
            "total_time_s": 0.0,
            "final_gaussians": 0.0,
            "num_steps": 0.0,
        }

    psnrs = [float(s.psnr) for s in steps]
    if len(psnrs) == 1:
        psnr_auc = psnrs[0]
    else:
        trapz = sum(0.5 * (psnrs[i] + psnrs[i + 1]) for i in range(len(psnrs) - 1))
        psnr_auc = trapz / (len(psnrs) - 1)

    initial_psnr = psnrs[0]
    final_psnr = psnrs[-1]
    return {
        "initial_psnr": float(initial_psnr),
        "final_psnr": float(final_psnr),
        "psnr_auc": float(psnr_auc),
        "final_ssim": float(steps[-1].ssim),
        "total_delta_psnr": float(final_psnr - initial_psnr),
        "total_travel": float(sum(float(s.travel_dist) for s in steps)),
        "total_time_s": float(sum(float(s.step_time_s) for s in steps)),
        "final_gaussians": float(steps[-1].n_gaussians),
        "num_steps": float(len(steps)),
    }


@dataclass
class EpisodeTape:
    """Serializable replay tape for one policy evaluation episode."""

    scene: str
    backend: str
    policy_name: str
    seed: int
    budget: int
    steps: list[StepRecord] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.steps and not self.summary:
            self.summary = compute_episode_summary(self.steps)

    def append(self, record: StepRecord) -> None:
        """Append a step record and update summary metrics."""
        self.steps.append(record)
        self.summary = compute_episode_summary(self.steps)

    def finalize(self) -> dict[str, float]:
        """Recompute and return summary metrics."""
        self.summary = compute_episode_summary(self.steps)
        return self.summary

    @property
    def final_psnr(self) -> float:
        return float(self.summary.get("final_psnr", 0.0))

    @property
    def psnr_auc(self) -> float:
        return float(self.summary.get("psnr_auc", 0.0))

    @property
    def final_ssim(self) -> float:
        return float(self.summary.get("final_ssim", 0.0))

    @property
    def total_travel(self) -> float:
        return float(self.summary.get("total_travel", 0.0))

    @property
    def total_time_s(self) -> float:
        return float(self.summary.get("total_time_s", 0.0))

    @property
    def final_gaussians(self) -> int:
        return int(self.summary.get("final_gaussians", 0))

    def to_dict(self) -> dict[str, Any]:
        summary = self.summary or compute_episode_summary(self.steps)
        return {
            "version": 1,
            "scene": self.scene,
            "backend": self.backend,
            "policy_name": self.policy_name,
            "seed": int(self.seed),
            "budget": int(self.budget),
            "summary": {k: float(v) for k, v in summary.items()},
            "metadata": dict(self.metadata),
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeTape:
        steps = [StepRecord.from_dict(s) for s in data.get("steps", [])]
        summary_raw = data.get("summary")
        summary = (
            {k: float(v) for k, v in summary_raw.items()}
            if isinstance(summary_raw, dict) and summary_raw
            else compute_episode_summary(steps)
        )
        return cls(
            scene=str(data["scene"]),
            backend=str(data["backend"]),
            policy_name=str(data["policy_name"]),
            seed=int(data["seed"]),
            budget=int(data["budget"]),
            steps=steps,
            summary=summary,
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> Path:
        """Write tape as JSON to ``path``, creating parent directories as needed."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> EpisodeTape:
        """Load an EpisodeTape from a JSON file."""
        src = Path(path)
        data = json.loads(src.read_text(encoding="utf-8"))
        return cls.from_dict(data)
