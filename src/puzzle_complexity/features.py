"""Perceptual CIELAB color and rotation-robust brushstroke/texture feature extraction.

All features are scaled using fixed physical/perceptual constants (never per-image
z-scoring) so that visually uniform images (such as a solid-color puzzle) produce
near-zero pairwise visual distances rather than amplifying sensor/quantization noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import laplace, sobel
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist

from .slicer import SlicedPuzzle


@dataclass
class PieceFeatures:
    """Per-piece perceptual feature matrices and calibrated pairwise distances."""

    # Calibrated feature matrices, shape (N, D)
    color_features: np.ndarray
    pattern_features: np.ndarray
    combined_features: np.ndarray
    # Pairwise perceptual distances in ΔE-equivalent units, shape (N, N)
    color_distances: np.ndarray
    pattern_distances: np.ndarray
    visual_distances: np.ndarray
    # Mean RGB per piece in [0, 255] for UI/cluster swatches, shape (N, 3)
    mean_rgb: np.ndarray


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array (..., 3) in [0, 255] to CIE L*a*b* (D65 illuminant).

    Returns float32 array with L* in [0, 100], a* and b* roughly in [-128, 127].
    """
    srgb = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )

    # sRGB -> XYZ (D65)
    r = linear[..., 0]
    g = linear[..., 1]
    b = linear[..., 2]

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0  # (6/29)^3
    kappa = 24389.0 / 27.0  # (29/3)^3

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx = _f(x)
    fy = _f(y)
    fz = _f(z)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _gabor_kernel(wavelength: float, theta: float, sigma: float, gamma: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Construct zero-mean real and imaginary 2D Gabor kernels."""
    radius = max(3, int(round(2.5 * sigma)))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float32)
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    envelope = np.exp(-0.5 * (x_theta**2 + (gamma * y_theta) ** 2) / (sigma**2))
    phase = 2.0 * np.pi * x_theta / wavelength
    real_k = envelope * np.cos(phase)
    imag_k = envelope * np.sin(phase)

    # Zero-mean & L1-normalize so flat regions yield exact 0 response and scale is invariant
    real_k -= real_k.mean()
    imag_k -= imag_k.mean()
    real_norm = np.sum(np.abs(real_k)) + 1e-8
    imag_norm = np.sum(np.abs(imag_k)) + 1e-8
    return (real_k / real_norm).astype(np.float32), (imag_k / imag_norm).astype(np.float32)


def _soft_marginal_hist(values: np.ndarray, low: float, high: float, n_bins: int) -> np.ndarray:
    """Vectorized linear-interpolated (soft) marginal histogram per tile.

    Args:
        values: Shape (N, P) array of scalar channel values per piece.
        low: Lower bin center bound.
        high: Upper bin center bound.
        n_bins: Number of bins.

    Returns:
        Shape (N, n_bins) array of normalized soft histograms summing to 1 per row.
    """
    n_tiles, n_pixels = values.shape
    scaled = np.clip((values - low) / (high - low), 0.0, 1.0) * (n_bins - 1)
    idx_lo = np.floor(scaled).astype(np.int32)
    idx_hi = np.minimum(idx_lo + 1, n_bins - 1)
    frac_hi = scaled - idx_lo
    frac_lo = 1.0 - frac_hi

    hist = np.zeros((n_tiles, n_bins), dtype=np.float32)
    row_idx = np.repeat(np.arange(n_tiles, dtype=np.int32), n_pixels)
    np.add.at(hist, (row_idx, idx_lo.ravel()), frac_lo.ravel())
    np.add.at(hist, (row_idx, idx_hi.ravel()), frac_hi.ravel())
    hist /= float(n_pixels)
    return hist


def _reshape_to_tiles(field_2d: np.ndarray, rows: int, cols: int, tile_size: int) -> np.ndarray:
    """Reshape a (rows*tile_size, cols*tile_size) 2D map into (N, tile_size*tile_size)."""
    return (
        field_2d.reshape(rows, tile_size, cols, tile_size)
        .transpose(0, 2, 1, 3)
        .reshape(rows * cols, tile_size * tile_size)
    )


def extract_piece_features(
    sliced: SlicedPuzzle,
    pattern_weight: float = 0.35,
) -> PieceFeatures:
    """Extract calibrated CIELAB color and multi-scale Gabor/edge pattern features.

    Args:
        sliced: Output of `slice_image`.
        pattern_weight: Weight in [0, 1] for pattern vs. color distance.

    Returns:
        PieceFeatures with feature vectors and pairwise perceptual distance matrices.
    """
    rows = sliced.grid.rows
    cols = sliced.grid.cols
    tile_size = sliced.grid.tile_size
    n_pieces = sliced.grid.actual_pieces

    # 1. Convert full working image to CIELAB once
    lab_full = rgb_to_lab(sliced.working_rgb)
    tiles_lab = (
        lab_full.reshape(rows, tile_size, cols, tile_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n_pieces, tile_size * tile_size, 3)
    )
    mean_rgb = sliced.tiles_rgb.mean(axis=(2, 3)).reshape(n_pieces, 3)

    # --- COLOR FEATURES (calibrated in ΔE-equivalent units) ---
    lab_mean = tiles_lab.mean(axis=1)  # (N, 3)
    lab_std = tiles_lab.std(axis=1)  # (N, 3)
    q10, q50, q90 = np.percentile(tiles_lab, [10, 50, 90], axis=1)
    spread_hi = q90 - q50  # (N, 3)
    spread_lo = q50 - q10  # (N, 3)

    # Soft marginal histograms capture multi-color content (e.g. bright star on dark sky)
    hist_l = _soft_marginal_hist(tiles_lab[:, :, 0], 0.0, 100.0, 6)
    hist_a = _soft_marginal_hist(tiles_lab[:, :, 1], -85.0, 85.0, 6)
    hist_b = _soft_marginal_hist(tiles_lab[:, :, 2], -85.0, 85.0, 6)

    # Fixed perceptual weights so two solid pieces with ΔE=d have ~d distance
    color_features = np.concatenate(
        [
            lab_mean * 0.90,
            lab_std * 0.65,
            spread_hi * 0.35,
            spread_lo * 0.35,
            hist_l * 18.0,
            hist_a * 16.0,
            hist_b * 16.0,
        ],
        axis=1,
    ).astype(np.float32)

    # --- PATTERN / BRUSHSTROKE FEATURES (rotation-robust, on luminance L*) ---
    L_full = lab_full[:, :, 0]

    # Sobel edge magnitude (divided by 4.0 to match standard finite-difference scale)
    gx = sobel(L_full, axis=1, mode="reflect") / 4.0
    gy = sobel(L_full, axis=0, mode="reflect") / 4.0
    grad_mag = np.hypot(gx, gy)
    grad_tiles = _reshape_to_tiles(grad_mag, rows, cols, tile_size)
    grad_mean = grad_tiles.mean(axis=1, keepdims=True)
    grad_std = grad_tiles.std(axis=1, keepdims=True)
    grad_p90 = np.percentile(grad_tiles, 90, axis=1, keepdims=True)

    # Laplacian fine detail / impasto roughness
    lap_mag = np.abs(laplace(L_full, mode="reflect")) / 4.0
    lap_tiles = _reshape_to_tiles(lap_mag, rows, cols, tile_size)
    lap_mean = lap_tiles.mean(axis=1, keepdims=True)
    lap_std = lap_tiles.std(axis=1, keepdims=True)

    # Multi-scale Gabor filter bank (2 wavelengths x 4 orientations)
    # Aggregated across orientations for rotation invariance, plus anisotropy
    # (std across orientations) to distinguish directional swirls/strokes from isotropic clouds.
    gabor_feats: list[np.ndarray] = []
    wavelengths = (4.0, 8.5)
    orientations = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)

    for wl in wavelengths:
        sigma = 0.56 * wl
        orient_means = []
        orient_stds = []
        for theta in orientations:
            k_re, k_im = _gabor_kernel(wl, theta, sigma)
            pad = k_re.shape[0] // 2
            L_pad = np.pad(L_full, pad, mode="reflect")
            r_re = fftconvolve(L_pad, k_re, mode="valid")
            r_im = fftconvolve(L_pad, k_im, mode="valid")
            mag = np.hypot(r_re, r_im)
            mag_tiles = _reshape_to_tiles(mag, rows, cols, tile_size)
            orient_means.append(mag_tiles.mean(axis=1))
            orient_stds.append(mag_tiles.std(axis=1))

        # Shape: (N, 4)
        om = np.stack(orient_means, axis=1)
        os_ = np.stack(orient_stds, axis=1)

        # Rotation-invariant summaries: mean energy, texture variability, and stroke directionality
        gabor_feats.append(om.mean(axis=1, keepdims=True))
        gabor_feats.append(os_.mean(axis=1, keepdims=True))
        gabor_feats.append(om.std(axis=1, keepdims=True))  # Anisotropy (swirl/line strength)

    # Chromatic texture: gradient magnitude on a* and b* channels captures color-edge transitions
    ga = np.hypot(
        sobel(lab_full[:, :, 1], axis=1, mode="reflect") / 4.0,
        sobel(lab_full[:, :, 1], axis=0, mode="reflect") / 4.0,
    )
    gb = np.hypot(
        sobel(lab_full[:, :, 2], axis=1, mode="reflect") / 4.0,
        sobel(lab_full[:, :, 2], axis=0, mode="reflect") / 4.0,
    )
    chroma_edge = np.hypot(ga, gb)
    chroma_edge_tiles = _reshape_to_tiles(chroma_edge, rows, cols, tile_size)
    chroma_edge_mean = chroma_edge_tiles.mean(axis=1, keepdims=True)
    chroma_edge_std = chroma_edge_tiles.std(axis=1, keepdims=True)

    # Scale texture features to ΔE-equivalent perceptual range (~0-45 for typical paintings)
    pattern_features = np.concatenate(
        [
            grad_mean * 1.15,
            grad_std * 0.90,
            grad_p90 * 0.45,
            lap_mean * 0.85,
            lap_std * 0.65,
            chroma_edge_mean * 0.80,
            chroma_edge_std * 0.60,
            *[gf * 2.2 for gf in gabor_feats],
        ],
        axis=1,
    ).astype(np.float32)

    # Combined weighted feature matrix so Euclidean distance equals weighted perceptual distance
    w_c = float(np.sqrt(max(0.0, 1.0 - pattern_weight)))
    w_p = float(np.sqrt(max(0.0, pattern_weight)))
    combined_features = np.concatenate(
        [color_features * w_c, pattern_features * w_p],
        axis=1,
    ).astype(np.float32)

    # Pairwise distance matrices (fast BLAS-backed Euclidean distances via cdist)
    color_distances = cdist(color_features, color_features, metric="euclidean").astype(np.float32)
    pattern_distances = cdist(pattern_features, pattern_features, metric="euclidean").astype(np.float32)
    visual_distances = np.sqrt(
        (1.0 - pattern_weight) * (color_distances**2) + pattern_weight * (pattern_distances**2)
    ).astype(np.float32)

    return PieceFeatures(
        color_features=color_features,
        pattern_features=pattern_features,
        combined_features=combined_features,
        color_distances=color_distances,
        pattern_distances=pattern_distances,
        visual_distances=visual_distances,
        mean_rgb=mean_rgb.astype(np.float32),
    )
