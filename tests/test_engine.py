"""Unit tests validating slicing geometry, perceptual features, and complexity invariants."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from puzzle_complexity import (
    PuzzleConfig,
    analyze_image,
    generate_1d_gradient,
    generate_2d_gradient,
    generate_checkerboard,
    generate_color_blocks,
    generate_solid_color,
    load_builtin_sample,
)
from puzzle_complexity.features import extract_piece_features, rgb_to_lab
from puzzle_complexity.slicer import compute_grid_dimensions, slice_image


def test_grid_dimensions_respect_aspect_ratio() -> None:
    rows, cols = compute_grid_dimensions(1600, 900, target_pieces=500)
    assert abs(rows * cols - 500) / 500 < 0.08
    assert abs((cols / rows) - (1600 / 900)) < 0.15

    rows_sq, cols_sq = compute_grid_dimensions(800, 800, target_pieces=400)
    assert rows_sq == 20 and cols_sq == 20


def test_rgb_to_lab_known_anchors() -> None:
    # Black -> L* = 0, White -> L* = 100, neutral gray -> a* = b* = 0
    rgb = np.array([[[0, 0, 0], [255, 255, 255], [128, 128, 128]]], dtype=np.float32)
    lab = rgb_to_lab(rgb)
    assert lab[0, 0, 0] == pytest.approx(0.0, abs=0.1)
    assert lab[0, 1, 0] == pytest.approx(100.0, abs=0.1)
    assert lab[0, 2, 1] == pytest.approx(0.0, abs=0.2)
    assert lab[0, 2, 2] == pytest.approx(0.0, abs=0.2)


def test_solid_color_has_zero_visual_distance_and_max_complexity() -> None:
    solid = generate_solid_color(400, 300, rgb=(42, 78, 136))
    sliced = slice_image(solid, target_pieces=100)
    feats = extract_piece_features(sliced)
    assert float(feats.visual_distances.max()) == pytest.approx(0.0, abs=1e-4)

    result = analyze_image(solid, PuzzleConfig(target_pieces=120))
    assert result.complexity_score == pytest.approx(100.0, abs=0.5)
    assert result.difficulty_tier == "Brutal"
    assert result.sub_metrics.n_clusters == 1
    assert result.sub_metrics.non_local_confusability == pytest.approx(100.0, abs=0.5)


def test_synthetic_benchmark_difficulty_ordering() -> None:
    cfg = PuzzleConfig(target_pieces=240)
    res_solid = analyze_image(generate_solid_color(), cfg)
    res_checker = analyze_image(generate_checkerboard(), cfg)
    res_1d = analyze_image(generate_1d_gradient(), cfg)
    res_2d = analyze_image(generate_2d_gradient(), cfg)
    res_blocks = analyze_image(generate_color_blocks(), cfg)

    # Solid and repeating checkerboard must be dramatically harder than spatially organized images
    assert res_solid.complexity_score > res_checker.complexity_score > res_1d.complexity_score
    assert res_1d.complexity_score > res_2d.complexity_score
    assert res_1d.complexity_score > res_blocks.complexity_score

    # 2D gradient has strong positive correlation between geospatial and visual distance
    assert res_2d.sub_metrics.spatial_visual_correlation > 0.75
    # 12 distinct color blocks are cleanly clustered into multiple compact islands
    assert res_blocks.sub_metrics.n_clusters >= 8
    assert res_blocks.sub_metrics.cluster_scatter < 35.0
    # Checkerboard is scattered everywhere
    assert res_checker.sub_metrics.cluster_scatter > 80.0
    assert res_checker.sub_metrics.non_local_confusability > 85.0


def test_pattern_distinguishes_same_color_different_texture() -> None:
    # Create an image with identical mean gray everywhere: left half flat, right half striped
    h, w = 240, 320
    arr = np.full((h, w, 3), 128, dtype=np.uint8)
    # High-contrast fine stripes on the right half with exact mean 128
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = np.where((xx % 4) < 2, 200, 56).astype(np.uint8)
    arr[:, w // 2 :, 0] = stripes[:, w // 2 :]
    arr[:, w // 2 :, 1] = stripes[:, w // 2 :]
    arr[:, w // 2 :, 2] = stripes[:, w // 2 :]
    img = Image.fromarray(arr, mode="RGB")

    res_pattern = analyze_image(img, PuzzleConfig(target_pieces=120, pattern_weight=0.85))
    # Left half vs. right half should be distinguishable by pattern, so far less than solid color
    assert res_pattern.complexity_score < 80.0
    assert res_pattern.pattern_only_confusability < 80.0


def test_impressionist_paintings_ordering_and_piece_scaling() -> None:
    _, night = load_builtin_sample("swirling_night_sky")
    _, lilies = load_builtin_sample("water_lilies_pond")
    _, harbor = load_builtin_sample("coastal_town_study")

    cfg_med = PuzzleConfig(target_pieces=300)
    res_harbor = analyze_image(harbor, cfg_med)
    res_night = analyze_image(night, cfg_med)
    res_lilies = analyze_image(lilies, cfg_med)

    # Dappled water lilies > swirling night sky > structured colorful coastal town
    assert res_lilies.complexity_score > res_night.complexity_score > res_harbor.complexity_score

    # Increasing piece count increases effective look-alike candidates per piece
    res_night_large = analyze_image(night, PuzzleConfig(target_pieces=1000))
    assert (
        res_night_large.sub_metrics.avg_lookalikes_per_piece
        > res_night.sub_metrics.avg_lookalikes_per_piece * 2.0
    )


def test_result_serialization_and_shapes() -> None:
    _, night = load_builtin_sample("swirling_night_sky")
    res = analyze_image(night, PuzzleConfig(target_pieces=150, top_k_lookalikes=6))
    n = res.grid.actual_pieces
    assert len(res.piece_confusability) == n
    assert len(res.piece_cluster_ids) == n
    assert len(res.piece_lookalikes) == n
    assert len(res.piece_lookalikes[0]) == 6
    assert len(res.distance_curve) >= 5
    payload = res.to_dict()
    assert payload["complexity_score"] == res.complexity_score
    assert payload["grid"]["actual_pieces"] == n
