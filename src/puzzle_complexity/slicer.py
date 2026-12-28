"""Aspect-ratio-matched grid slicing and geospatial coordinate geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from .models import GridSpec


@dataclass
class SlicedPuzzle:
    """Resized image tiles and normalized geospatial coordinates."""

    grid: GridSpec
    # Shape: (rows, cols, tile_size, tile_size, 3), float32 in [0, 255]
    tiles_rgb: np.ndarray
    # Full working RGB image resized to (rows * tile_size, cols * tile_size, 3)
    working_rgb: np.ndarray
    # Normalized piece centers in aspect-preserving coordinates where board diagonal = 1.0
    # Shape: (N, 2) with columns (x, y)
    coords: np.ndarray
    # Pairwise Euclidean geospatial distance matrix, shape (N, N), values in [0, 1]
    geo_distances: np.ndarray


def compute_grid_dimensions(
    width: int,
    height: int,
    target_pieces: int,
) -> tuple[int, int]:
    """Choose (rows, cols) closely matching target_pieces and image aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    aspect = width / height
    ideal_cols = math.sqrt(target_pieces * aspect)
    ideal_rows = math.sqrt(target_pieces / aspect)

    best_pair: tuple[int, int] | None = None
    best_cost = float("inf")

    min_r = max(2, int(math.floor(ideal_rows * 0.75)))
    max_r = max(min_r + 1, int(math.ceil(ideal_rows * 1.25)) + 1)

    for r in range(min_r, max_r + 1):
        c_est = max(2, round(target_pieces / r))
        for c in range(max(2, c_est - 2), c_est + 3):
            count_err = abs(r * c - target_pieces) / target_pieces
            ratio_err = abs(math.log((c / r) / aspect))
            cost = count_err + 0.45 * ratio_err
            if cost < best_cost:
                best_cost = cost
                best_pair = (r, c)

    assert best_pair is not None
    return best_pair


def choose_tile_size(rows: int, cols: int) -> int:
    """Pick a per-tile pixel resolution that preserves texture while staying fast."""
    total = rows * cols
    if total <= 250:
        return 32
    if total <= 900:
        return 24
    if total <= 2000:
        return 20
    return 16


def slice_image(image: Image.Image, target_pieces: int) -> SlicedPuzzle:
    """Slice a PIL image into an aspect-ratio-matched grid of rectangular tiles.

    Args:
        image: Input PIL image (converted to RGB if needed).
        target_pieces: Desired total piece count.

    Returns:
        SlicedPuzzle containing tiles, working RGB array, and geospatial distances.
    """
    rgb_img = image.convert("RGB")
    orig_w, orig_h = rgb_img.size

    rows, cols = compute_grid_dimensions(orig_w, orig_h, target_pieces)
    tile_size = choose_tile_size(rows, cols)

    work_w = cols * tile_size
    work_h = rows * tile_size
    resized = rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
    working_rgb = np.asarray(resized, dtype=np.float32)

    # Reshape (rows * tile_size, cols * tile_size, 3) -> (rows, cols, tile_size, tile_size, 3)
    tiles_rgb = (
        working_rgb.reshape(rows, tile_size, cols, tile_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .copy()
    )

    # Normalized aspect-preserving coordinates where board diagonal equals 1.0
    diag = math.hypot(orig_w, orig_h)
    norm_w = orig_w / diag
    norm_h = orig_h / diag

    xs = (np.arange(cols, dtype=np.float64) + 0.5) / cols * norm_w
    ys = (np.arange(rows, dtype=np.float64) + 0.5) / rows * norm_h
    grid_x, grid_y = np.meshgrid(xs, ys)
    coords = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    geo_distances = cdist(coords, coords, metric="euclidean").astype(np.float32)

    grid = GridSpec(
        rows=rows,
        cols=cols,
        actual_pieces=rows * cols,
        image_width=orig_w,
        image_height=orig_h,
        tile_size=tile_size,
    )

    return SlicedPuzzle(
        grid=grid,
        tiles_rgb=tiles_rgb,
        working_rgb=working_rgb,
        coords=coords,
        geo_distances=geo_distances,
    )
