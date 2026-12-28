"""Jigsaw puzzle complexity analysis engine."""

from .benchmarks import (
    SampleEntry,
    generate_1d_gradient,
    generate_2d_gradient,
    generate_checkerboard,
    generate_color_blocks,
    generate_solid_color,
    list_builtin_samples,
    load_builtin_sample,
)
from .metrics import analyze_image
from .models import (
    AnalysisResult,
    ClusterSummary,
    DistanceCurvePoint,
    GridSpec,
    PuzzleConfig,
    SubMetrics,
)

__all__ = [
    "AnalysisResult",
    "ClusterSummary",
    "DistanceCurvePoint",
    "GridSpec",
    "PuzzleConfig",
    "SampleEntry",
    "SubMetrics",
    "analyze_image",
    "generate_1d_gradient",
    "generate_2d_gradient",
    "generate_checkerboard",
    "generate_color_blocks",
    "generate_solid_color",
    "list_builtin_samples",
    "load_builtin_sample",
]
