"""Data models for the jigsaw puzzle complexity engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PuzzleConfig:
    """Configuration for slicing and evaluating a puzzle image.

    Attributes:
        target_pieces: Desired number of jigsaw pieces (actual grid rows * cols
            will closely match this while respecting image aspect ratio).
        pattern_weight: Balance between texture/pattern distance (1.0) and
            perceptual CIELAB color distance (0.0). Default 0.35 weights color
            at 65% and brushstroke/pattern texture at 35%.
        similarity_sigma: Perceptual distance scale (in ΔE-equivalent units)
            controlling how quickly visual similarity decays with distance.
        max_clusters: Upper bound for automatic visual cluster count selection.
        top_k_lookalikes: Number of top visual look-alike pieces to store per
            piece for interactive inspection.
    """

    target_pieces: int = 500
    pattern_weight: float = 0.35
    similarity_sigma: float = 10.5
    max_clusters: int = 12
    top_k_lookalikes: int = 8

    def __post_init__(self) -> None:
        if not (16 <= self.target_pieces <= 4000):
            raise ValueError("target_pieces must be between 16 and 4000.")
        if not (0.0 <= self.pattern_weight <= 1.0):
            raise ValueError("pattern_weight must be between 0.0 and 1.0.")
        if self.similarity_sigma <= 0:
            raise ValueError("similarity_sigma must be positive.")
        if self.max_clusters < 2:
            raise ValueError("max_clusters must be at least 2.")


@dataclass
class GridSpec:
    """Actual grid dimensions and image geometry."""

    rows: int
    cols: int
    actual_pieces: int
    image_width: int
    image_height: int
    tile_size: int


@dataclass
class SubMetrics:
    """Interpretable sub-metrics, each scaled 0-100 (higher = harder)."""

    non_local_confusability: float
    spatial_visual_discordance: float
    cluster_difficulty: float
    cluster_scatter: float

    # Fine-grained diagnostic stats
    spatial_visual_correlation: float  # Spearman rho in [-1, 1]
    local_visual_distance: float  # Mean ΔE-eq distance to 8-neighbors
    far_visual_distance: float  # Mean ΔE-eq distance to distant pieces
    silhouette_score: float  # Visual cluster separability in [-1, 1]
    n_clusters: int  # Detected visual sorting piles
    effective_clusters: float  # 1 / Simpson concentration index
    largest_cluster_fraction: float  # Share of pieces in the single biggest pile
    avg_lookalikes_per_piece: float  # Mean effective visual twins per piece
    mean_cluster_components: float  # Size-weighted mean spatial islands per visual pile


@dataclass
class ClusterSummary:
    """Summary of one visual sorting cluster."""

    cluster_id: int
    piece_count: int
    fraction: float
    mean_rgb: tuple[int, int, int]
    hex_color: str
    spatial_dispersion: float  # 0-1 relative to whole board
    connected_components: int
    fragmentation: float  # 0-1 (0 = single contiguous region)


@dataclass
class DistanceCurvePoint:
    """One bin of the geospatial-distance vs. visual-distance diagnostic curve."""

    geo_distance: float  # Bin center in normalized board diagonal [0, 1]
    mean_visual_distance: float
    p25_visual_distance: float
    p75_visual_distance: float
    mean_similarity: float
    pair_count: int


@dataclass
class AnalysisResult:
    """Complete puzzle complexity analysis output."""

    complexity_score: float  # 0-100 overall difficulty score
    difficulty_tier: str  # Easy / Moderate / Challenging / Hard / Brutal
    summary_insight: str
    config: PuzzleConfig
    grid: GridSpec
    sub_metrics: SubMetrics
    clusters: list[ClusterSummary]
    distance_curve: list[DistanceCurvePoint]
    # Per-piece arrays of length actual_pieces (row-major: idx = r * cols + c)
    piece_confusability: list[float]  # 0-1 per piece for heatmap overlay
    piece_cluster_ids: list[int]  # 0..(n_clusters-1) per piece
    piece_lookalikes: list[list[dict[str, float | int]]] = field(default_factory=list)
    color_only_confusability: float = 0.0
    pattern_only_confusability: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return asdict(self)
