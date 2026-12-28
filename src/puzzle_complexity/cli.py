"""Command-line interface for the jigsaw puzzle complexity engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import analyze_image
from .models import PuzzleConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="puzzle-complexity",
        description="Compute a jigsaw puzzle complexity score for an image.",
    )
    parser.add_argument("image", type=Path, help="Path to the input image.")
    parser.add_argument(
        "-p",
        "--pieces",
        type=int,
        default=500,
        help="Target number of jigsaw pieces (default: 500).",
    )
    parser.add_argument(
        "--pattern-weight",
        type=float,
        default=0.35,
        help="Pattern/texture vs. color weight in [0, 1] (default: 0.35).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=10.5,
        help="Perceptual similarity bandwidth in ΔE-equivalent units (default: 10.5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output full analysis as JSON.",
    )
    args = parser.parse_args(argv)

    if not args.image.exists():
        print(f"Error: file not found: {args.image}", file=sys.stderr)
        return 1

    cfg = PuzzleConfig(
        target_pieces=args.pieces,
        pattern_weight=args.pattern_weight,
        similarity_sigma=args.sigma,
    )
    result = analyze_image(args.image, cfg)

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    sm = result.sub_metrics
    print(f"Image: {args.image.name} ({result.grid.image_width}x{result.grid.image_height})")
    print(
        f"Grid:  {result.grid.cols} x {result.grid.rows} = {result.grid.actual_pieces} pieces"
    )
    print("-" * 58)
    print(f"Puzzle Complexity Score:  {result.complexity_score:5.1f} / 100  [{result.difficulty_tier}]")
    print("-" * 58)
    print(f"  Non-Local Confusability:    {sm.non_local_confusability:5.1f} / 100  (~{sm.avg_lookalikes_per_piece:.1f} twins/piece)")
    print(f"  Spatial-Visual Discordance: {sm.spatial_visual_discordance:5.1f} / 100  (Spearman ρ = {sm.spatial_visual_correlation:+.2f})")
    print(f"  Visual Cluster Difficulty:  {sm.cluster_difficulty:5.1f} / 100  ({sm.n_clusters} piles, sil = {sm.silhouette_score:.2f})")
    print(f"  Cluster Spatial Scatter:    {sm.cluster_scatter:5.1f} / 100  ({sm.mean_cluster_components:.1f} islands/pile)")
    print("-" * 58)
    print(f"Insight: {result.summary_insight}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
