"""Auto-discovery Model Zoo registry for Viewfinder-GS checkpoints.

Inspects `.pt`/`.pth` (PyTorch `VisualPointerNet` and `AttentionPointerNet`) and
`.zip` (SB3 `MaskablePPO`) checkpoints, extracts human-readable display labels
and JSON-safe metadata, and exposes a deterministic directory scanner for both
the Live Coach HUD server and the Arena CLI.
"""

from __future__ import annotations

import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

_SUPPORTED_SUFFIXES = frozenset({".pt", ".pth", ".zip"})

_ARCH_DISPLAY_NAMES: dict[str, str] = {
    "visual_pointer": "Visual PPO",
    "attention_pointer": "Attention PPO",
    "maskable_ppo": "Maskable PPO",
}

_ARCH_SPEC_PREFIX: dict[str, str] = {
    "visual_pointer": "visual",
    "attention_pointer": "attention",
    "maskable_ppo": "ppo",
}

_PREFIX_STRIP_PATTERNS: tuple[str, ...] = (
    r"^visual[_-]?pointer[_-]?",
    r"^visual[_-]?ppo[_-]?",
    r"^visual[_-]?",
    r"^attention[_-]?pointer[_-]?",
    r"^attention[_-]?ppo[_-]?",
    r"^attn[_-]?ppo[_-]?",
    r"^attention[_-]?",
    r"^maskable[_-]?ppo[_-]?",
    r"^ppo[_-]?",
)


@dataclass(frozen=True)
class ModelEntry:
    """Descriptor for a discovered checkpoint in the Model Zoo."""

    alias: str
    spec: str
    arch: str
    label: str
    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary for HTTP APIs."""
        return {
            "alias": self.alias,
            "spec": self.spec,
            "arch": self.arch,
            "label": self.label,
            "path": str(self.path),
            "metadata": _json_safe(self.metadata),
        }


def _json_safe(value: Any) -> Any:
    """Recursively convert values into JSON-serializable Python primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    # Handle numpy/torch scalar types without requiring numpy import here.
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError, RuntimeError):
            return str(value)
    return str(value)


def _format_display_label(alias: str, arch: str, metadata: dict[str, Any]) -> str:
    """Build a compact, human-readable label for the HUD policy selector."""
    explicit = metadata.get("label") or metadata.get("display_name")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    arch_name = _ARCH_DISPLAY_NAMES.get(arch, arch)
    short = alias
    for pattern in _PREFIX_STRIP_PATTERNS:
        stripped = re.sub(pattern, "", short, flags=re.IGNORECASE)
        if stripped and stripped != short:
            short = stripped
            break
    short = short.replace("_", " ").replace("-", " ").strip()
    if not short:
        short = alias

    return f"{arch_name} ({short})"


def _detect_pt_arch(payload: dict[str, Any]) -> str:
    """Distinguish `'visual_pointer'` vs `'attention_pointer'` from a `.pt` dict."""
    if "model_state_dict" not in payload:
        raise ValueError("Invalid checkpoint: missing 'model_state_dict'.")

    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    arch_field = payload.get("arch")

    # Explicit string markers on top-level payload or metadata
    candidates: list[Any] = [
        payload.get("arch_type"),
        payload.get("policy_type"),
        payload.get("model_type"),
        arch_field if isinstance(arch_field, str) else None,
        arch_field.get("type") if isinstance(arch_field, dict) else None,
        arch_field.get("arch") if isinstance(arch_field, dict) else None,
        meta.get("arch"),
        meta.get("arch_type"),
        meta.get("policy_type"),
    ]
    for marker in candidates:
        if isinstance(marker, str):
            low = marker.strip().lower()
            if "visual" in low:
                return "visual_pointer"
            if "attention" in low:
                return "attention_pointer"

    # Structural hints in arch_config / arch dict
    arch_cfg = payload.get("arch_config")
    for cfg in (arch_field, arch_cfg):
        if isinstance(cfg, dict) and any(
            k in cfg
            for k in (
                "d_vis",
                "vis_dim",
                "visual_dim",
                "visual_stat_dim",
                "probe_height",
                "probe_width",
            )
        ):
            return "visual_pointer"

    # Fallback: inspect state_dict parameter names for visual encoder weights
    state_dict = payload.get("model_state_dict")
    if isinstance(state_dict, dict):
        for key in state_dict:
            k_low = str(key).lower()
            if (
                "vis_encoder" in k_low
                or "visual_encoder" in k_low
                or "unprobed_vis_embed" in k_low
            ):
                return "visual_pointer"

    return "attention_pointer"


def _extract_pt_metadata(payload: dict[str, Any], arch: str) -> dict[str, Any]:
    """Extract normalized, JSON-safe metadata from a `.pt` checkpoint dict."""
    raw_meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    raw_cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    arch_cfg = (
        payload.get("arch_config")
        if isinstance(payload.get("arch_config"), dict)
        else (payload.get("arch") if isinstance(payload.get("arch"), dict) else {})
    )

    meta: dict[str, Any] = dict(_json_safe(raw_meta))
    meta["arch"] = arch

    # Surface key training/architecture fields consistently at top level
    if "train_scenes" not in meta:
        if "scenes" in raw_meta:
            meta["train_scenes"] = _json_safe(raw_meta["scenes"])
        elif "scene" in raw_meta:
            meta["train_scenes"] = [_json_safe(raw_meta["scene"])]

    if "travel_cost" not in meta:
        for key in ("travel_cost_weight", "travel_cost"):
            if key in raw_meta:
                meta["travel_cost"] = _json_safe(raw_meta[key])
                break
            if key in raw_cfg:
                meta["travel_cost"] = _json_safe(raw_cfg[key])
                break

    if "init_mode" not in meta and "init_mode" in raw_cfg:
        meta["init_mode"] = _json_safe(raw_cfg["init_mode"])

    for key in (
        "feat_dim",
        "global_dim",
        "d_model",
        "d_vis",
        "probe_k",
        "visual_probe_k",
        "visual_probe_size",
        "sh_degree",
        "budget",
        "include_recon_features",
        "include_visual_probes",
    ):
        if key not in meta and key in arch_cfg:
            meta[key] = _json_safe(arch_cfg[key])
        elif key not in meta and key in raw_cfg:
            meta[key] = _json_safe(raw_cfg[key])

    return meta


def inspect_checkpoint(path: str | Path, *, alias: str | None = None) -> ModelEntry:
    """Inspect a single `.pt`/`.pth` or `.zip` checkpoint and return a `ModelEntry`.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the extension is unsupported or the checkpoint is malformed.
    """
    ckpt_path = Path(path)
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    suffix = ckpt_path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported checkpoint extension {suffix!r} for {ckpt_path}; "
            f"expected one of {sorted(_SUPPORTED_SUFFIXES)}."
        )

    resolved_alias = alias or ckpt_path.stem

    if suffix == ".zip":
        try:
            with zipfile.ZipFile(ckpt_path, "r") as zf:
                names = zf.namelist()
                if not names:
                    raise ValueError(f"Empty zip archive: {ckpt_path}")
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Corrupted zip checkpoint {ckpt_path}: {exc}") from exc

        arch = "maskable_ppo"
        metadata: dict[str, Any] = {"arch": arch}
        label = _format_display_label(resolved_alias, arch, metadata)
        return ModelEntry(
            alias=resolved_alias,
            spec=f"{_ARCH_SPEC_PREFIX[arch]}:{ckpt_path}",
            arch=arch,
            label=label,
            path=ckpt_path,
            metadata=metadata,
        )

    # PyTorch checkpoint (.pt / .pth)
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Failed to load PyTorch checkpoint {ckpt_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected dict checkpoint payload in {ckpt_path}, got {type(payload).__name__}."
        )

    arch = _detect_pt_arch(payload)
    metadata = _extract_pt_metadata(payload, arch)
    label = _format_display_label(resolved_alias, arch, metadata)
    spec = f"{_ARCH_SPEC_PREFIX[arch]}:{ckpt_path}"
    return ModelEntry(
        alias=resolved_alias,
        spec=spec,
        arch=arch,
        label=label,
        path=ckpt_path,
        metadata=metadata,
    )


def discover_models(
    models_dir: str | Path,
    *,
    recursive: bool = True,
) -> list[ModelEntry]:
    """Scan `models_dir` for valid `.pt`/`.pth`/`.zip` checkpoints.

    Results are sorted deterministically by relative path. Corrupted or
    unreadable files are skipped gracefully with a `UserWarning`.
    """
    root = Path(models_dir)
    if not root.exists() or not root.is_dir():
        return []

    iterator = root.rglob("*") if recursive else root.iterdir()
    candidate_files = sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    entries: list[ModelEntry] = []
    used_aliases: set[str] = set()

    for ckpt in candidate_files:
        rel_no_ext = ckpt.relative_to(root).with_suffix("")
        base_alias = ckpt.stem
        alias = base_alias
        if alias in used_aliases:
            alias = "_".join(rel_no_ext.parts)
            counter = 2
            while alias in used_aliases:
                alias = f"{base_alias}_{counter}"
                counter += 1

        try:
            entry = inspect_checkpoint(ckpt, alias=alias)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            warnings.warn(
                f"Skipping unreadable checkpoint {ckpt}: {exc}",
                UserWarning,
                stacklevel=2,
            )
            continue

        used_aliases.add(entry.alias)
        entries.append(entry)

    return entries
