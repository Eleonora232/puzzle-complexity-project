# Jigsaw Puzzle Complexity Engine

An interpretable Python analysis engine and interactive web atelier that scores how difficult an image is as an **X-piece jigsaw puzzle** (assuming random piece cuts and uninformative edge shapes).

Born from the experience of assembling a 1,500-piece Van Gogh *Starry Night*, the engine formalizes a core spatial–visual insight:

> A puzzle becomes harder when **geographically distant pieces look visually similar** in color and brushwork/pattern (like a solid sky or swirling blue eddies), and easier when pieces **resemble their immediate neighbors**, separate cleanly into **distinct visual sorting piles**, and form **compact contiguous regions**.

---

## How the Complexity Score Works (0–100)

Given an image and target piece count $X$:

1. **Aspect-Ratio-Matched Piece Slicing (`slicer.py`)**
   Slices the image into an $R \times C \approx X$ grid preserving aspect ratio, with piece centers normalized so the puzzle diagonal equals $1.0$.
2. **Perceptual Color & Brushwork Features (`features.py`)**
   Extracts fixed-scale perceptual descriptors (never blindly z-scored per image, so solid-color images retain zero visual distance):
   - **CIELAB Color**: per-piece mean, standard deviation, quantile spread ($q_{10}, q_{50}, q_{90}$), and soft marginal $L^*, a^*, b^*$ histograms.
   - **Rotation-Robust Pattern / Texture**: Sobel luminance & chromatic edge energy, Laplacian impasto detail, and a multi-scale 2D Gabor filter bank (aggregated across orientations for rotation invariance, plus orientation anisotropy to distinguish directional swirls from flat washes).
3. **Four Interpretable Sub-Metrics (`metrics.py`)**
   - **Non-Local Confusability (40%)**: Expected geospatial placement error under a perceptual similarity kernel $S_{ij} = \exp(-d_{\text{vis},ij}^2 / 2\sigma^2)$, normalized by the uniform/solid-color baseline. Also produces a **per-piece difficulty heatmap** and each piece's top visual look-alikes.
   - **Spatial–Visual Discordance (20%)**: Compares local 8-neighbor visual distance against far-piece visual distance plus Spearman rank correlation $\rho(d_{\text{geo}}, d_{\text{vis}})$.
   - **Visual Cluster Difficulty (20%)**: Automatically partitions pieces into visual sorting piles (KMeans with silhouette + variance-explained selection) and measures pile concentration (Simpson index) and boundary ambiguity.
   - **Cluster Spatial Scatter (20%)**: Measures whether each visual sorting pile forms one compact contiguous island or shatters into disconnected fragments scattered across the board.

---

## Quick Start

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run the Interactive Web Atelier

```bash
python -m puzzle_complexity.web --port 8000
```

Features:
- Upload any painting or photo, or explore built-in Impressionist studies and synthetic calibration benchmarks.
- Adjust target piece count ($25$–$2{,}000$) and the Color vs. Pattern weight.
- Toggle **Difficulty Heatmap**, **Visual Sorting Piles**, and **Cut Lines** overlays.
- **Click any piece** on the canvas to highlight its closest **visual twins** across the puzzle.
- Inspect the **Geospatial Distance vs. Visual Dissimilarity** curve and compare runs in the session log.

### CLI Usage

```bash
puzzle-complexity samples/swirling_night_sky.jpg --pieces 1500
puzzle-complexity samples/water_lilies_pond.jpg --pieces 500 --json
```

### Python API

```python
from puzzle_complexity import PuzzleConfig, analyze_image

result = analyze_image(
    "samples/swirling_night_sky.jpg",
    PuzzleConfig(target_pieces=1500, pattern_weight=0.35),
)
print(result.complexity_score, result.difficulty_tier)
print(result.summary_insight)
```

### Run Tests

```bash
pytest -v
```
