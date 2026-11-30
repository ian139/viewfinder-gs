"""Core 3DGS scene loading, incremental GPU training, and fast mock backend."""

from viewfinder_gs.core.mock import MockGSTrainer
from viewfinder_gs.core.render_probe import (
    VISUAL_STAT_BLUR,
    VISUAL_STAT_DIM,
    VISUAL_STAT_EDGE_SPARSITY,
    VISUAL_STAT_GRAY_HOLE,
    VISUAL_STAT_LOCAL_VAR_INV,
    VisualProbeResult,
    compute_render_quality_stats,
    probe_candidate_renders,
)
from viewfinder_gs.core.scene import SceneBundle
from viewfinder_gs.core.trainer import (
    EvalMetrics,
    GSTrainer,
    IncrementalGSTrainer,
    StepMetrics,
)
from viewfinder_gs.core.visibility import (
    RECON_EMPTY_GRID_RATIO,
    RECON_FEATURE_DIM,
    RECON_FRUSTUM_DENSITY,
    RECON_LOW_OPACITY_RATIO,
    RECON_NOVEL_SURFACE_VIS,
    compute_candidate_visibility_features,
)

__all__ = [
    "RECON_EMPTY_GRID_RATIO",
    "RECON_FEATURE_DIM",
    "RECON_FRUSTUM_DENSITY",
    "RECON_LOW_OPACITY_RATIO",
    "RECON_NOVEL_SURFACE_VIS",
    "VISUAL_STAT_BLUR",
    "VISUAL_STAT_DIM",
    "VISUAL_STAT_EDGE_SPARSITY",
    "VISUAL_STAT_GRAY_HOLE",
    "VISUAL_STAT_LOCAL_VAR_INV",
    "EvalMetrics",
    "GSTrainer",
    "IncrementalGSTrainer",
    "MockGSTrainer",
    "SceneBundle",
    "StepMetrics",
    "VisualProbeResult",
    "compute_candidate_visibility_features",
    "compute_render_quality_stats",
    "probe_candidate_renders",
]
