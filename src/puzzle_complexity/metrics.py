"""Core jigsaw puzzle complexity metrics and analysis pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as ndimage_label
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .features import PieceFeatures, extract_piece_features
from .models import (
    AnalysisResult,
    ClusterSummary,
    DistanceCurvePoint,
    PuzzleConfig,
    SubMetrics,
)
from .slicer import SlicedPuzzle, slice_image


def _compute_confusability(
    dist_matrix: np.ndarray,
    geo_distances: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute per-piece non-local visual confusability and similarity matrix.

    For each piece i, the visual similarity kernel S_ij = exp(-d_vis^2 / (2*sigma^2))
    defines a visual matching distribution P(j | i) = S_ij / sum_k S_ik.
    The expected geospatial placement error is E_i = sum_j P(j | i) * d_geo_ij,
    normalized against the uniform/solid-color baseline E_max_i = mean_j(d_geo_ij).

    Returns:
        (per_piece_confusability [0..1], similarity_matrix, avg_lookalikes_per_piece)
    """
    sim = np.exp(-0.5 * (dist_matrix / sigma) ** 2).astype(np.float32)
    denom = sim.sum(axis=1)
    expected_geo_err = (sim * geo_distances).sum(axis=1) / np.maximum(denom, 1e-8)
    baseline_geo_err = geo_distances.mean(axis=1)

    per_piece = np.clip(expected_geo_err / np.maximum(baseline_geo_err, 1e-8), 0.0, 1.0)
    # Effective number of non-self look-alike pieces per piece
    avg_lookalikes = float(np.mean(np.maximum(denom - 1.0, 0.0)))
    return per_piece.astype(np.float32), sim, avg_lookalikes


def _compute_spatial_visual_discordance(
    geo_distances: np.ndarray,
    visual_distances: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[float, float, float, float]:
    """Measure how poorly visual dissimilarity tracks geospatial distance.

    Returns:
        (discordance_0_100, spearman_rho, local_visual_dist, far_visual_dist)
    """
    n = rows * cols
    tri_i, tri_j = np.triu_indices(n, k=1)
    geo_pairs = geo_distances[tri_i, tri_j]
    vis_pairs = visual_distances[tri_i, tri_j]

    # Spearman correlation (deterministic subsample if very large for speed)
    if float(np.std(vis_pairs)) < 1e-5:
        rho = 0.0
    else:
        max_sample = 80_000
        if len(geo_pairs) > max_sample:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(geo_pairs), size=max_sample, replace=False)
            rho_val = spearmanr(geo_pairs[idx], vis_pairs[idx]).statistic
        else:
            rho_val = spearmanr(geo_pairs, vis_pairs).statistic
        rho = 0.0 if np.isnan(rho_val) else float(rho_val)

    # Local 8-neighbor visual distance on the grid
    local_dists: list[float] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r_start = max(0, -dr)
            r_end = min(rows, rows - dr)
            c_start = max(0, -dc)
            c_end = min(cols, cols - dc)
            r_idx, c_idx = np.meshgrid(
                np.arange(r_start, r_end),
                np.arange(c_start, c_end),
                indexing="ij",
            )
            src = (r_idx * cols + c_idx).ravel()
            dst = ((r_idx + dr) * cols + (c_idx + dc)).ravel()
            local_dists.append(float(visual_distances[src, dst].mean()))

    local_vis = float(np.mean(local_dists)) if local_dists else 0.0

    # Far visual distance: pairs separated by at least 35% of the board diagonal
    far_mask = geo_pairs >= 0.35
    if np.any(far_mask):
        far_vis = float(vis_pairs[far_mask].mean())
    else:
        far_vis = float(vis_pairs.mean()) if len(vis_pairs) else 0.0

    # Local-to-global ratio with perceptual noise floor (2.0 ΔE-eq)
    local_global_ratio = float(np.clip((local_vis + 2.0) / (far_vis + 2.0), 0.0, 1.0))
    corr_discordance = float(np.clip(1.0 - max(rho, 0.0), 0.0, 1.0))

    discordance = 100.0 * (0.65 * local_global_ratio + 0.35 * corr_discordance)
    return float(np.clip(discordance, 0.0, 100.0)), rho, local_vis, far_vis


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _cluster_pieces(
    features: PieceFeatures,
    sliced: SlicedPuzzle,
    max_clusters: int,
) -> tuple[np.ndarray, float, float, float, float, list[ClusterSummary], float]:
    """Cluster pieces purely by visual appearance and measure clusterability + spatial scatter.

    Returns:
        (labels, silhouette, cluster_difficulty_0_100, cluster_scatter_0_100,
         effective_clusters, cluster_summaries, mean_cluster_components)
    """
    n = sliced.grid.actual_pieces
    rows, cols = sliced.grid.rows, sliced.grid.cols
    tri_i, tri_j = np.triu_indices(n, k=1)
    vis_upper = features.visual_distances[tri_i, tri_j]
    board_mean_geo = float(sliced.geo_distances[tri_i, tri_j].mean())

    p90_vis = float(np.percentile(vis_upper, 90)) if len(vis_upper) else 0.0
    X = features.combined_features

    # Check if image is perceptually uniform (cannot be meaningfully sorted into visual piles)
    best_labels = np.zeros(n, dtype=np.int32)
    best_k = 1
    best_sil = 0.0

    if p90_vis >= 6.5 and n >= 16:
        n_unique = int(np.unique(np.round(X, decimals=3), axis=0).shape[0])
        k_upper = min(max_clusters, max(2, n // 8), n_unique)
        sil_sample = min(n, 600)
        total_var = float(np.sum((X - X.mean(axis=0)) ** 2)) + 1e-8
        best_score = -1.0

        for k in range(2, k_upper + 1):
            km = KMeans(n_clusters=k, n_init=3, max_iter=150, random_state=42)
            labels = km.fit_predict(X)
            counts = np.bincount(labels, minlength=k)
            if counts.min() < 2:
                continue

            # Ensure centroids are perceptually distinct (avoid splitting uniform noise)
            centroid_dists = cdist(km.cluster_centers_, km.cluster_centers_, metric="euclidean")
            np.fill_diagonal(centroid_dists, np.inf)
            min_centroid_gap = float(centroid_dists.min())
            if min_centroid_gap < 8.0:
                continue

            sil = float(
                silhouette_score(
                    X,
                    labels,
                    metric="euclidean",
                    sample_size=sil_sample if n > sil_sample else None,
                    random_state=42,
                )
            )
            if sil < 0.14:
                continue

            # Combine cluster boundary quality (silhouette) with visual variance explained (R^2)
            # so multi-region paintings find natural sorting piles instead of stopping at k=2.
            r2 = float(np.clip(1.0 - km.inertia_ / total_var, 0.0, 1.0))
            selection_score = sil * (0.35 + 0.65 * r2)
            if selection_score > best_score:
                best_score = selection_score
                best_sil = sil
                best_k = k
                best_labels = labels.astype(np.int32)

    # Relabel clusters in descending order of piece count for stable presentation
    counts_raw = np.bincount(best_labels, minlength=best_k)
    order = np.argsort(-counts_raw)
    remap = np.empty_like(order)
    remap[order] = np.arange(best_k)
    labels = remap[best_labels]

    counts = np.bincount(labels, minlength=best_k)
    fracs = counts / float(n)
    simpson = float(np.sum(fracs**2))
    effective_clusters = 1.0 / max(simpson, 1e-8)

    if best_k == 1:
        cluster_difficulty = 100.0
        cluster_scatter = 100.0
    else:
        pile_penalty = float(np.sqrt(simpson))
        boundary_ambiguity = float(np.clip(1.0 - max(best_sil, 0.0), 0.0, 1.0))
        cluster_difficulty = float(
            np.clip(100.0 * (0.55 * pile_penalty + 0.45 * boundary_ambiguity), 0.0, 100.0)
        )

    # Per-cluster spatial dispersion and connected-component fragmentation
    summaries: list[ClusterSummary] = []
    weighted_scatter = 0.0
    weighted_components = 0.0
    label_grid = labels.reshape(rows, cols)

    for cid in range(best_k):
        idx = np.where(labels == cid)[0]
        cnt = int(len(idx))
        frac = cnt / float(n)

        mean_c = features.mean_rgb[idx].mean(axis=0)
        rgb_tuple = (
            int(np.clip(round(float(mean_c[0])), 0, 255)),
            int(np.clip(round(float(mean_c[1])), 0, 255)),
            int(np.clip(round(float(mean_c[2])), 0, 255)),
        )

        # Spatial dispersion inside this visual cluster vs. whole board
        if cnt <= 1:
            dispersion = 0.0
        else:
            sub_geo = sliced.geo_distances[np.ix_(idx, idx)]
            sub_i, sub_j = np.triu_indices(cnt, k=1)
            mean_intra_geo = float(sub_geo[sub_i, sub_j].mean())
            dispersion = float(np.clip(mean_intra_geo / max(board_mean_geo, 1e-8), 0.0, 1.0))

        # 4-connected islands on the piece grid
        mask = label_grid == cid
        comp_map, n_comp = ndimage_label(mask)
        if n_comp > 0:
            comp_sizes = np.bincount(comp_map.ravel())[1:]
            largest_comp = int(comp_sizes.max())
            fragmentation = float(1.0 - largest_comp / float(cnt))
        else:
            largest_comp = 0
            fragmentation = 0.0

        if best_k > 1:
            weighted_scatter += frac * (0.60 * dispersion + 0.40 * fragmentation)
        weighted_components += frac * float(n_comp)

        summaries.append(
            ClusterSummary(
                cluster_id=cid,
                piece_count=cnt,
                fraction=round(frac, 4),
                mean_rgb=rgb_tuple,
                hex_color=_rgb_to_hex(rgb_tuple),
                spatial_dispersion=round(dispersion, 4),
                connected_components=int(n_comp),
                fragmentation=round(fragmentation, 4),
            )
        )

    if best_k > 1:
        cluster_scatter = float(np.clip(100.0 * weighted_scatter, 0.0, 100.0))

    return (
        labels,
        best_sil,
        cluster_difficulty,
        cluster_scatter,
        effective_clusters,
        summaries,
        weighted_components,
    )


def _compute_distance_curve(
    geo_distances: np.ndarray,
    visual_distances: np.ndarray,
    similarity_matrix: np.ndarray,
    n_bins: int = 14,
) -> list[DistanceCurvePoint]:
    """Bin pairwise geospatial distances to visualize visual-distance vs. spatial-distance."""
    n = geo_distances.shape[0]
    tri_i, tri_j = np.triu_indices(n, k=1)
    geo = geo_distances[tri_i, tri_j]
    vis = visual_distances[tri_i, tri_j]
    sim = similarity_matrix[tri_i, tri_j]

    max_geo = float(geo.max()) if len(geo) else 1.0
    edges = np.linspace(0.0, max_geo + 1e-6, n_bins + 1)
    points: list[DistanceCurvePoint] = []

    for b in range(n_bins):
        mask = (geo >= edges[b]) & (geo < edges[b + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        v_bin = vis[mask]
        s_bin = sim[mask]
        p25, p75 = np.percentile(v_bin, [25, 75])
        points.append(
            DistanceCurvePoint(
                geo_distance=round(float(0.5 * (edges[b] + edges[b + 1])), 4),
                mean_visual_distance=round(float(v_bin.mean()), 2),
                p25_visual_distance=round(float(p25), 2),
                p75_visual_distance=round(float(p75), 2),
                mean_similarity=round(float(s_bin.mean()), 4),
                pair_count=cnt,
            )
        )
    return points


def _extract_top_lookalikes(
    similarity_matrix: np.ndarray,
    geo_distances: np.ndarray,
    visual_distances: np.ndarray,
    cols: int,
    top_k: int,
) -> list[list[dict[str, float | int]]]:
    """For each piece, extract its top-k visually most similar non-self pieces."""
    n = similarity_matrix.shape[0]
    k = min(top_k, max(0, n - 1))
    if k == 0:
        return [[] for _ in range(n)]

    sim_no_self = similarity_matrix.copy()
    np.fill_diagonal(sim_no_self, -1.0)

    # argpartition is O(N) per row instead of O(N log N)
    top_idx = np.argpartition(-sim_no_self, kth=k - 1, axis=1)[:, :k]
    result: list[list[dict[str, float | int]]] = []

    for i in range(n):
        row_candidates = top_idx[i]
        row_sims = sim_no_self[i, row_candidates]
        order = np.argsort(-row_sims)
        ordered_idx = row_candidates[order]

        entries: list[dict[str, float | int]] = []
        for j in ordered_idx:
            j_int = int(j)
            entries.append(
                {
                    "piece_idx": j_int,
                    "row": j_int // cols,
                    "col": j_int % cols,
                    "similarity": round(float(similarity_matrix[i, j_int]), 3),
                    "geo_distance": round(float(geo_distances[i, j_int]), 3),
                    "visual_distance": round(float(visual_distances[i, j_int]), 2),
                }
            )
        result.append(entries)

    return result


def _difficulty_tier(score: float) -> str:
    if score < 34:
        return "Easy"
    if score < 48:
        return "Moderate"
    if score < 64:
        return "Challenging"
    if score < 76:
        return "Hard"
    return "Brutal"


def _build_insight(sub: SubMetrics, score: float, actual_pieces: int) -> str:
    """Generate a concise human-readable explanation of what drives the score."""
    if sub.n_clusters == 1:
        return (
            f"Nearly uniform surface across all {actual_pieces} pieces with no distinct "
            f"visual sorting piles — almost every piece resembles distant pieces across the board."
        )

    drivers: list[tuple[float, str]] = [
        (
            sub.non_local_confusability,
            f"high far-field look-alike density (~{sub.avg_lookalikes_per_piece:.1f} visual twins per piece)",
        ),
        (
            sub.cluster_scatter,
            f"scattered visual regions (averaging {sub.mean_cluster_components:.1f} disconnected islands per pile)",
        ),
        (
            sub.cluster_difficulty,
            f"soft, overlapping sorting piles ({sub.n_clusters} clusters, largest holding {sub.largest_cluster_fraction * 100:.0f}% of pieces)",
        ),
        (
            sub.spatial_visual_discordance,
            f"weak alignment between visual similarity and spatial proximity (ρ = {sub.spatial_visual_correlation:.2f})",
        ),
    ]
    drivers.sort(key=lambda item: item[0], reverse=True)

    if score < 35:
        return (
            f"Well-structured for a {actual_pieces}-piece puzzle: {sub.n_clusters} clean visual piles "
            f"with strong spatial locality (ρ = {sub.spatial_visual_correlation:.2f}) make regional assembly straightforward."
        )

    top_reason, second_reason = drivers[0][1], drivers[1][1]
    return f"Difficulty is primarily driven by {top_reason}, compounded by {second_reason}."


def analyze_image(
    image: Image.Image | str | Path,
    config: PuzzleConfig | None = None,
) -> AnalysisResult:
    """Analyze an image and compute its jigsaw puzzle complexity score and diagnostics.

    Args:
        image: A PIL Image or path to an image file.
        config: Optional PuzzleConfig; uses sensible defaults if omitted.

    Returns:
        AnalysisResult with overall 0-100 complexity score, 4 sub-metrics,
        per-piece heatmap data, visual clusters, look-alike graph, and distance curve.
    """
    cfg = config or PuzzleConfig()
    pil_img = Image.open(image) if isinstance(image, (str, Path)) else image

    sliced = slice_image(pil_img, cfg.target_pieces)
    features = extract_piece_features(sliced, pattern_weight=cfg.pattern_weight)

    # 1. Non-Local Confusability (combined + color-only + pattern-only diagnostics)
    piece_conf, sim_matrix, avg_lookalikes = _compute_confusability(
        features.visual_distances, sliced.geo_distances, cfg.similarity_sigma
    )
    non_local_conf = float(np.clip(100.0 * piece_conf.mean(), 0.0, 100.0))

    color_conf_arr, _, _ = _compute_confusability(
        features.color_distances, sliced.geo_distances, cfg.similarity_sigma
    )
    pattern_conf_arr, _, _ = _compute_confusability(
        features.pattern_distances, sliced.geo_distances, cfg.similarity_sigma
    )
    color_only_conf = float(np.clip(100.0 * color_conf_arr.mean(), 0.0, 100.0))
    pattern_only_conf = float(np.clip(100.0 * pattern_conf_arr.mean(), 0.0, 100.0))

    # 2. Spatial-Visual Discordance
    discordance, rho, local_vis, far_vis = _compute_spatial_visual_discordance(
        sliced.geo_distances,
        features.visual_distances,
        sliced.grid.rows,
        sliced.grid.cols,
    )

    # 3 & 4. Visual Cluster Difficulty + Cluster Spatial Scatter
    (
        labels,
        sil,
        cluster_diff,
        cluster_scatter,
        eff_clusters,
        cluster_summaries,
        mean_components,
    ) = _cluster_pieces(features, sliced, cfg.max_clusters)

    largest_frac = cluster_summaries[0].fraction if cluster_summaries else 1.0

    # Weighted overall complexity score (0-100)
    overall = float(
        np.clip(
            0.40 * non_local_conf
            + 0.20 * discordance
            + 0.20 * cluster_diff
            + 0.20 * cluster_scatter,
            0.0,
            100.0,
        )
    )

    sub_metrics = SubMetrics(
        non_local_confusability=round(non_local_conf, 2),
        spatial_visual_discordance=round(discordance, 2),
        cluster_difficulty=round(cluster_diff, 2),
        cluster_scatter=round(cluster_scatter, 2),
        spatial_visual_correlation=round(rho, 4),
        local_visual_distance=round(local_vis, 2),
        far_visual_distance=round(far_vis, 2),
        silhouette_score=round(sil, 4),
        n_clusters=len(cluster_summaries),
        effective_clusters=round(eff_clusters, 2),
        largest_cluster_fraction=round(largest_frac, 4),
        avg_lookalikes_per_piece=round(avg_lookalikes, 2),
        mean_cluster_components=round(mean_components, 2),
    )

    distance_curve = _compute_distance_curve(
        sliced.geo_distances, features.visual_distances, sim_matrix
    )
    lookalikes = _extract_top_lookalikes(
        sim_matrix,
        sliced.geo_distances,
        features.visual_distances,
        sliced.grid.cols,
        cfg.top_k_lookalikes,
    )

    tier = _difficulty_tier(overall)
    insight = _build_insight(sub_metrics, overall, sliced.grid.actual_pieces)

    return AnalysisResult(
        complexity_score=round(overall, 2),
        difficulty_tier=tier,
        summary_insight=insight,
        config=cfg,
        grid=sliced.grid,
        sub_metrics=sub_metrics,
        clusters=cluster_summaries,
        distance_curve=distance_curve,
        piece_confusability=[round(float(v), 4) for v in piece_conf],
        piece_cluster_ids=[int(c) for c in labels],
        piece_lookalikes=lookalikes,
        color_only_confusability=round(color_only_conf, 2),
        pattern_only_confusability=round(pattern_only_conf, 2),
    )
