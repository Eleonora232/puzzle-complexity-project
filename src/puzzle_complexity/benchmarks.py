"""Synthetic benchmark generators and built-in gallery sample catalog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SampleEntry:
    """Metadata for a built-in gallery sample or synthetic benchmark."""

    id: str
    title: str
    subtitle: str
    category: str  # "painting" | "benchmark"
    expected_feel: str
    file_path: Path | None = None


def generate_solid_color(
    width: int = 640,
    height: int = 480,
    rgb: tuple[int, int, int] = (34, 62, 118),
) -> Image.Image:
    """Single solid color canvas — theoretical maximum puzzle complexity."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return Image.fromarray(arr, mode="RGB")


def generate_checkerboard(
    width: int = 640,
    height: int = 480,
    cells_x: int = 16,
    cells_y: int = 12,
    color_a: tuple[int, int, int] = (25, 28, 34),
    color_b: tuple[int, int, int] = (238, 234, 224),
) -> Image.Image:
    """Repeating two-tone checkerboard — easy to sort into 2 piles, brutal to place."""
    yy, xx = np.mgrid[0:height, 0:width]
    cx = (xx * cells_x) // width
    cy = (yy * cells_y) // height
    mask = ((cx + cy) % 2) == 0
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[mask] = color_a
    arr[~mask] = color_b
    return Image.fromarray(arr, mode="RGB")


def generate_1d_gradient(width: int = 640, height: int = 480) -> Image.Image:
    """Horizontal gradient with vertical invariance — pieces along any column match."""
    t = np.linspace(0.0, 1.0, width, dtype=np.float32)
    r = (35 + 205 * t).astype(np.uint8)
    g = (65 + 145 * np.sin(np.pi * t)).astype(np.uint8)
    b = (210 - 175 * t).astype(np.uint8)
    row = np.stack([r, g, b], axis=-1)
    arr = np.broadcast_to(row[None, :, :], (height, width, 3)).copy()
    return Image.fromarray(arr, mode="RGB")


def generate_2d_gradient(width: int = 640, height: int = 480) -> Image.Image:
    """Smooth 2D color field where every (x, y) location has a unique hue/luminance."""
    u = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    r = np.clip(25 + 220 * u, 0, 255).astype(np.uint8)
    g = np.clip(35 + 200 * v, 0, 255).astype(np.uint8)
    b = np.clip(235 - 115 * u - 105 * v, 0, 255).astype(np.uint8)
    arr = np.stack(
        [
            np.broadcast_to(r, (height, width)),
            np.broadcast_to(g, (height, width)),
            b,
        ],
        axis=-1,
    )
    return Image.fromarray(arr, mode="RGB")


def generate_color_blocks(
    width: int = 640,
    height: int = 480,
    grid_rows: int = 3,
    grid_cols: int = 4,
) -> Image.Image:
    """Twelve distinct, crisp contiguous color blocks — easy to sort and assemble."""
    palette = [
        (206, 58, 52),    # crimson
        (235, 148, 42),   # marigold
        (242, 212, 72),   # canary
        (72, 162, 89),    # emerald
        (46, 134, 171),   # cerulean
        (45, 62, 132),    # cobalt
        (132, 66, 152),   # plum
        (219, 107, 146),  # rose
        (28, 32, 38),     # charcoal
        (238, 232, 218),  # cream
        (134, 88, 52),    # umber
        (42, 172, 162),   # turquoise
    ]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    bh = height // grid_rows
    bw = width // grid_cols
    idx = 0
    for r in range(grid_rows):
        y0 = r * bh
        y1 = height if r == grid_rows - 1 else (r + 1) * bh
        for c in range(grid_cols):
            x0 = c * bw
            x1 = width if c == grid_cols - 1 else (c + 1) * bw
            arr[y0:y1, x0:x1] = palette[idx % len(palette)]
            idx += 1
    return Image.fromarray(arr, mode="RGB")


def get_samples_dir() -> Path:
    """Locate the repository's samples/ directory."""
    # .../src/puzzle_complexity/benchmarks.py -> repo root is 3 parents up
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "samples"


def list_builtin_samples() -> list[SampleEntry]:
    """Return all available gallery paintings and synthetic benchmarks."""
    samples_dir = get_samples_dir()
    entries: list[SampleEntry] = []

    paintings = [
        (
            "swirling_night_sky",
            "Swirling Night Sky",
            "Post-Impressionist impasto study (Starry Night inspiration)",
            "Hard",
            samples_dir / "swirling_night_sky.jpg",
        ),
        (
            "water_lilies_pond",
            "Water Lilies Pond",
            "Impressionist dappled reflections & floating blossoms",
            "Hard / Brutal",
            samples_dir / "water_lilies_pond.jpg",
        ),
        (
            "coastal_town_study",
            "Mediterranean Harbor",
            "Distinct sunlit roofs, turquoise harbor & green hills",
            "Moderate",
            samples_dir / "coastal_town_study.jpg",
        ),
    ]
    for sid, title, subtitle, feel, path in paintings:
        if path.exists():
            entries.append(
                SampleEntry(
                    id=sid,
                    title=title,
                    subtitle=subtitle,
                    category="painting",
                    expected_feel=feel,
                    file_path=path,
                )
            )

    benchmarks = [
        (
            "bench_solid",
            "Solid Prussian Blue",
            "Synthetic benchmark — zero visual variation",
            "Brutal (~100)",
        ),
        (
            "bench_checkerboard",
            "Repeating Checkerboard",
            "Synthetic benchmark — 2 piles scattered everywhere",
            "Brutal (~80+)",
        ),
        (
            "bench_1d_gradient",
            "1D Horizon Gradient",
            "Synthetic benchmark — unique X, identical along Y",
            "Moderate–Challenging",
        ),
        (
            "bench_2d_gradient",
            "2D Color Field",
            "Synthetic benchmark — every (x, y) coordinate unique",
            "Easy",
        ),
        (
            "bench_color_blocks",
            "12 Color Blocks",
            "Synthetic benchmark — crisp, contiguous visual clusters",
            "Easy",
        ),
    ]
    for sid, title, subtitle, feel in benchmarks:
        entries.append(
            SampleEntry(
                id=sid,
                title=title,
                subtitle=subtitle,
                category="benchmark",
                expected_feel=feel,
                file_path=None,
            )
        )
    return entries


def load_builtin_sample(sample_id: str) -> tuple[SampleEntry, Image.Image]:
    """Load a built-in gallery sample or generate a synthetic benchmark image."""
    catalog = {entry.id: entry for entry in list_builtin_samples()}
    if sample_id not in catalog:
        raise KeyError(f"Unknown sample_id: {sample_id!r}")

    entry = catalog[sample_id]
    if entry.file_path is not None:
        return entry, Image.open(entry.file_path).convert("RGB")

    generators = {
        "bench_solid": generate_solid_color,
        "bench_checkerboard": generate_checkerboard,
        "bench_1d_gradient": generate_1d_gradient,
        "bench_2d_gradient": generate_2d_gradient,
        "bench_color_blocks": generate_color_blocks,
    }
    return entry, generators[sample_id]()
