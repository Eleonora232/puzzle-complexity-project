/* Puzzle Complexity Atelier — Interactive Canvas, Twins Inspector & API Client */

(() => {
  const state = {
    samples: [],
    activeCategory: "painting",
    source: null, // { type: "sample", sampleId } | { type: "upload", file, objectUrl }
    imageEl: null,
    result: null,
    viewMode: "heatmap", // "heatmap" | "clusters" | "artwork"
    overlayOpacity: 0.62,
    showGrid: true,
    selectedPiece: null, // piece index or null
    selectedCluster: null, // cluster id or null
    hoveredPiece: null,
    history: [],
    isBusy: false,
  };

  // DOM References
  const el = {
    fileInput: document.getElementById("file-input"),
    dropzone: document.getElementById("dropzone"),
    sampleCards: document.getElementById("sample-cards"),
    tabBtns: document.querySelectorAll(".tab-btn"),
    segBtns: document.querySelectorAll(".seg-btn"),
    overlayOpacity: document.getElementById("overlay-opacity"),
    toggleGrid: document.getElementById("toggle-grid"),
    canvas: document.getElementById("puzzle-canvas"),
    canvasFrame: document.getElementById("canvas-frame"),
    canvasLoading: document.getElementById("canvas-loading"),
    loadingLabel: document.getElementById("loading-label"),
    tooltip: document.getElementById("piece-tooltip"),
    canvasLegend: document.getElementById("canvas-legend"),
    inspectorStatus: document.getElementById("inspector-status"),
    clearSelectionBtn: document.getElementById("clear-selection-btn"),
    piecesSlider: document.getElementById("pieces-slider"),
    piecesOutput: document.getElementById("pieces-output"),
    presetBtns: document.querySelectorAll(".preset-btn"),
    patternSlider: document.getElementById("pattern-slider"),
    patternOutput: document.getElementById("pattern-output"),
    reanalyzeBtn: document.getElementById("reanalyze-btn"),
    activeLabel: document.getElementById("active-artwork-label"),
    scoreValue: document.getElementById("score-value"),
    tierTag: document.getElementById("tier-tag"),
    gridMeta: document.getElementById("grid-meta"),
    summaryInsight: document.getElementById("summary-insight"),
    kpiTwins: document.getElementById("kpi-twins"),
    kpiPiles: document.getElementById("kpi-piles"),
    kpiPilesSub: document.getElementById("kpi-piles-sub"),
    kpiRho: document.getElementById("kpi-rho"),
    valConf: document.getElementById("val-conf"),
    barConf: document.getElementById("bar-conf"),
    noteConf: document.getElementById("note-conf"),
    valDisc: document.getElementById("val-disc"),
    barDisc: document.getElementById("bar-disc"),
    noteDisc: document.getElementById("note-disc"),
    valClst: document.getElementById("val-clst"),
    barClst: document.getElementById("bar-clst"),
    noteClst: document.getElementById("note-clst"),
    valSctt: document.getElementById("val-sctt"),
    barSctt: document.getElementById("bar-sctt"),
    noteSctt: document.getElementById("note-sctt"),
    clusterList: document.getElementById("cluster-list"),
    clearClusterBtn: document.getElementById("clear-cluster-btn"),
    curveSvg: document.getElementById("distance-curve-svg"),
    curveRhoBadge: document.getElementById("curve-rho-badge"),
    historySection: document.getElementById("history-section"),
    historyTbody: document.getElementById("history-tbody"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),
    toast: document.getElementById("toast"),
  };

  const ctx = el.canvas.getContext("2d");

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {
      el.toast.hidden = true;
    }, 3400);
  }

  function heatColor(t) {
    // Smooth museum-friendly perceptual ramp: cobalt -> sage -> ochre -> vermilion -> crimson
    const stops = [
      [0.0, [43, 108, 176]],
      [0.28, [56, 161, 105]],
      [0.56, [236, 201, 75]],
      [0.78, [221, 107, 32]],
      [1.0, [155, 28, 28]],
    ];
    const clamped = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, c0] = stops[i];
      const [t1, c1] = stops[i + 1];
      if (clamped >= t0 && clamped <= t1) {
        const f = (clamped - t0) / Math.max(t1 - t0, 1e-6);
        const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
        const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
        const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
        return `rgb(${r}, ${g}, ${b})`;
      }
    }
    return "rgb(155, 28, 28)";
  }

  function barColorForScore(score) {
    if (score < 34) return "#2d6a4f";
    if (score < 52) return "#b47b14";
    if (score < 72) return "#c2410c";
    return "#991b1b";
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not load preview image."));
      img.src = src;
    });
  }

  async function fetchSamples() {
    const resp = await fetch("/api/samples");
    if (!resp.ok) throw new Error("Failed to load built-in samples.");
    state.samples = await resp.json();
    renderSampleCards();

    // Auto-select Swirling Night Sky on first visit
    const defaultSample =
      state.samples.find((s) => s.id === "swirling_night_sky") || state.samples[0];
    if (defaultSample) {
      await selectSample(defaultSample.id);
    }
  }

  function renderSampleCards() {
    const filtered = state.samples.filter((s) => s.category === state.activeCategory);
    el.sampleCards.innerHTML = "";
    for (const s of filtered) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-card";
      if (state.source?.type === "sample" && state.source.sampleId === s.id) {
        btn.classList.add("active");
      }
      btn.dataset.sampleId = s.id;
      btn.innerHTML = `
        <img class="sample-thumb" src="${s.image_url}" alt="${s.title}" loading="lazy" />
        <span class="sample-info">
          <span class="sample-title">${s.title}</span>
          <span class="sample-feel">${s.expected_feel}</span>
        </span>
      `;
      btn.addEventListener("click", () => selectSample(s.id));
      el.sampleCards.appendChild(btn);
    }
  }

  async function selectSample(sampleId) {
    const sample = state.samples.find((s) => s.id === sampleId);
    if (!sample) return;
    if (state.source?.type === "upload" && state.source.objectUrl) {
      URL.revokeObjectURL(state.source.objectUrl);
    }
    state.source = { type: "sample", sampleId: sample.id };
    state.selectedPiece = null;
    state.selectedCluster = null;
    renderSampleCards();

    try {
      state.imageEl = await loadImageElement(sample.image_url);
      await runAnalysis();
    } catch (err) {
      showToast(err.message || "Error loading sample.");
    }
  }

  async function selectUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast("Please select a valid image file (PNG, JPEG, WebP).");
      return;
    }
    if (state.source?.type === "upload" && state.source.objectUrl) {
      URL.revokeObjectURL(state.source.objectUrl);
    }
    const objectUrl = URL.createObjectURL(file);
    state.source = { type: "upload", file, objectUrl };
    state.selectedPiece = null;
    state.selectedCluster = null;
    renderSampleCards();

    try {
      state.imageEl = await loadImageElement(objectUrl);
      await runAnalysis();
    } catch (err) {
      showToast(err.message || "Could not decode uploaded image.");
    }
  }

  function setBusy(busy, message = "Slicing pieces & extracting CIELAB + Gabor features…") {
    state.isBusy = busy;
    el.canvasLoading.hidden = !busy;
    el.loadingLabel.textContent = message;
    el.reanalyzeBtn.disabled = busy;
  }

  async function runAnalysis() {
    if (!state.source) return;
    const targetPieces = parseInt(el.piecesSlider.value, 10);
    const patternWeight = parseInt(el.patternSlider.value, 10) / 100;

    setBusy(true, `Analyzing ${targetPieces.toLocaleString()} pieces…`);
    try {
      let resp;
      if (state.source.type === "sample") {
        resp = await fetch("/api/analyze/sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_id: state.source.sampleId,
            target_pieces: targetPieces,
            pattern_weight: patternWeight,
          }),
        });
      } else {
        const fd = new FormData();
        fd.append("file", state.source.file);
        fd.append("target_pieces", String(targetPieces));
        fd.append("pattern_weight", String(patternWeight));
        resp = await fetch("/api/analyze/upload", { method: "POST", body: fd });
      }

      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `Analysis failed (${resp.status}).`);
      }

      const data = await resp.json();
      state.result = data;
      state.selectedPiece = null;
      state.selectedCluster = null;

      recordHistory(data);
      renderResults();
      drawCanvas();
    } catch (err) {
      showToast(err.message || "Analysis error.");
    } finally {
      setBusy(false);
    }
  }

  function recordHistory(result) {
    const key = `${result.label}|${result.grid.actual_pieces}|${result.config.pattern_weight}`;
    const existingIdx = state.history.findIndex((h) => h.key === key);
    const entry = {
      key,
      result,
      imageEl: state.imageEl,
      sourceSnapshot:
        state.source.type === "sample"
          ? { type: "sample", sampleId: state.source.sampleId }
          : { type: "upload", file: state.source.file, objectUrl: state.source.objectUrl },
    };
    if (existingIdx >= 0) {
      state.history.splice(existingIdx, 1);
    }
    state.history.unshift(entry);
    if (state.history.length > 12) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    if (state.history.length === 0) {
      el.historySection.hidden = true;
      return;
    }
    el.historySection.hidden = false;
    el.historyTbody.innerHTML = "";
    for (const item of state.history) {
      const r = item.result;
      const sm = r.sub_metrics;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.label}</strong></td>
        <td class="num">${r.grid.actual_pieces.toLocaleString()}</td>
        <td class="num"><strong>${r.complexity_score.toFixed(1)}</strong></td>
        <td><span class="tier-tag tier-${r.difficulty_tier}">${r.difficulty_tier}</span></td>
        <td class="num">${sm.non_local_confusability.toFixed(1)}</td>
        <td class="num">${sm.spatial_visual_discordance.toFixed(1)}</td>
        <td class="num">${sm.cluster_difficulty.toFixed(1)}</td>
        <td class="num">${sm.cluster_scatter.toFixed(1)}</td>
        <td class="num">${sm.avg_lookalikes_per_piece.toFixed(1)}</td>
      `;
      tr.addEventListener("click", () => {
        state.result = item.result;
        state.imageEl = item.imageEl;
        state.source = item.sourceSnapshot;
        state.selectedPiece = null;
        state.selectedCluster = null;
        el.piecesSlider.value = item.result.config.target_pieces;
        updatePiecesReadout();
        el.patternSlider.value = Math.round(item.result.config.pattern_weight * 100);
        updatePatternReadout();
        renderSampleCards();
        renderResults();
        drawCanvas();
      });
      el.historyTbody.appendChild(tr);
    }
  }

  function renderResults() {
    const r = state.result;
    if (!r) return;
    const sm = r.sub_metrics;

    el.activeLabel.textContent = r.label || "Artwork Analysis";
    el.scoreValue.textContent = r.complexity_score.toFixed(1);
    el.tierTag.textContent = r.difficulty_tier;
    el.tierTag.className = `tier-tag tier-${r.difficulty_tier}`;
    el.gridMeta.textContent = `${r.grid.cols} × ${r.grid.rows} (${r.grid.actual_pieces.toLocaleString()} pcs)`;
    el.summaryInsight.textContent = r.summary_insight;

    el.kpiTwins.textContent = sm.avg_lookalikes_per_piece.toFixed(1);
    el.kpiPiles.textContent = String(sm.n_clusters);
    el.kpiPilesSub.textContent = `${sm.effective_clusters.toFixed(1)} effective piles`;
    el.kpiRho.textContent = `${sm.spatial_visual_correlation >= 0 ? "+" : ""}${sm.spatial_visual_correlation.toFixed(2)}`;
    el.curveRhoBadge.textContent = `Spearman ρ = ${sm.spatial_visual_correlation >= 0 ? "+" : ""}${sm.spatial_visual_correlation.toFixed(2)}`;

    // Sub-metrics
    setMetricBar(el.valConf, el.barConf, sm.non_local_confusability);
    el.noteConf.textContent =
      `Color-only: ${r.color_only_confusability.toFixed(1)} · Pattern-only: ${r.pattern_only_confusability.toFixed(1)} (avg. ${sm.avg_lookalikes_per_piece.toFixed(1)} twins/piece).`;

    setMetricBar(el.valDisc, el.barDisc, sm.spatial_visual_discordance);
    el.noteDisc.textContent =
      `Local neighbor ΔE: ${sm.local_visual_distance.toFixed(1)} vs. far-piece ΔE: ${sm.far_visual_distance.toFixed(1)}.`;

    setMetricBar(el.valClst, el.barClst, sm.cluster_difficulty);
    el.noteClst.textContent =
      `${sm.n_clusters} visual pile${sm.n_clusters === 1 ? "" : "s"}, silhouette ${sm.silhouette_score.toFixed(2)}, largest pile ${(sm.largest_cluster_fraction * 100).toFixed(0)}%.`;

    setMetricBar(el.valSctt, el.barSctt, sm.cluster_scatter);
    el.noteSctt.textContent =
      `Visual piles fragment into ${sm.mean_cluster_components.toFixed(1)} spatial islands on average.`;

    renderClusterList(r.clusters);
    renderDistanceCurve(r.distance_curve);
    updateInspectorStatus();
  }

  function setMetricBar(valEl, barEl, value) {
    valEl.textContent = `${value.toFixed(1)}`;
    barEl.style.width = `${Math.max(2, Math.min(100, value))}%`;
    barEl.style.backgroundColor = barColorForScore(value);
  }

  function renderClusterList(clusters) {
    el.clusterList.innerHTML = "";
    el.clearClusterBtn.hidden = state.selectedCluster === null;

    for (const c of clusters) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cluster-item";
      if (state.selectedCluster === c.cluster_id) btn.classList.add("active");
      btn.innerHTML = `
        <span class="cluster-swatch" style="background:${c.hex_color}"></span>
        <span class="cluster-meta">
          <span class="cluster-title">Pile ${c.cluster_id + 1} · ${c.piece_count} pieces</span>
          <span class="cluster-sub">${c.connected_components} island${c.connected_components === 1 ? "" : "s"} · spread ${(c.spatial_dispersion * 100).toFixed(0)}%</span>
        </span>
        <span class="cluster-pct">${(c.fraction * 100).toFixed(1)}%</span>
      `;
      btn.addEventListener("click", () => {
        if (state.selectedCluster === c.cluster_id) {
          state.selectedCluster = null;
        } else {
          state.selectedCluster = c.cluster_id;
          state.selectedPiece = null;
          if (state.viewMode === "artwork") {
            setViewMode("clusters");
          }
        }
        renderClusterList(state.result.clusters);
        updateInspectorStatus();
        drawCanvas();
      });
      el.clusterList.appendChild(btn);
    }
  }

  function renderDistanceCurve(points) {
    const svg = el.curveSvg;
    svg.innerHTML = "";
    if (!points || points.length === 0) return;

    const W = 640;
    const H = 210;
    const pad = { top: 18, right: 20, bottom: 38, left: 52 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const maxX = Math.max(0.9, ...points.map((p) => p.geo_distance));
    const maxY = Math.max(35, ...points.map((p) => p.p75_visual_distance * 1.12));

    const sx = (x) => pad.left + (x / maxX) * pw;
    const sy = (y) => pad.top + ph - (y / maxY) * ph;

    const ns = "http://www.w3.org/2000/svg";
    const add = (tag, attrs, parent = svg) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      parent.appendChild(node);
      return node;
    };

    // Horizontal grid lines & Y labels
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const val = (maxY * i) / yTicks;
      const y = sy(val);
      add("line", {
        x1: pad.left,
        x2: W - pad.right,
        y1: y,
        y2: y,
        stroke: "rgba(28,25,23,0.09)",
        "stroke-width": 1,
      });
      const lbl = add("text", {
        x: pad.left - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "#78716c",
        "font-size": 10.5,
        "font-family": "JetBrains Mono, monospace",
      });
      lbl.textContent = val.toFixed(0);
    }

    // X ticks (Normalized Board Diagonal)
    for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
      const x = sx(frac * maxX);
      add("line", {
        x1: x,
        x2: x,
        y1: pad.top + ph,
        y2: pad.top + ph + 5,
        stroke: "rgba(28,25,23,0.22)",
      });
      const lbl = add("text", {
        x,
        y: pad.top + ph + 18,
        "text-anchor": "middle",
        fill: "#78716c",
        "font-size": 10.5,
        "font-family": "JetBrains Mono, monospace",
      });
      lbl.textContent = `${Math.round(frac * maxX * 100)}%`;
    }

    // Axis titles
    const xTitle = add("text", {
      x: pad.left + pw / 2,
      y: H - 4,
      "text-anchor": "middle",
      fill: "#57534e",
      "font-size": 11,
      "font-weight": 600,
    });
    xTitle.textContent = "Geospatial Distance (% of Puzzle Diagonal — Near → Far)";

    const yTitle = add("text", {
      x: 14,
      y: pad.top + ph / 2,
      "text-anchor": "middle",
      fill: "#57534e",
      "font-size": 11,
      "font-weight": 600,
      transform: `rotate(-90 14 ${pad.top + ph / 2})`,
    });
    yTitle.textContent = "Visual ΔE Distance";

    // IQR shaded polygon (25th - 75th percentile)
    const upperPts = points.map((p) => `${sx(p.geo_distance).toFixed(1)},${sy(p.p75_visual_distance).toFixed(1)}`);
    const lowerPts = [...points]
      .reverse()
      .map((p) => `${sx(p.geo_distance).toFixed(1)},${sy(p.p25_visual_distance).toFixed(1)}`);
    add("polygon", {
      points: [...upperPts, ...lowerPts].join(" "),
      fill: "rgba(35, 71, 122, 0.13)",
    });

    // Mean line
    const linePath = points
      .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.geo_distance).toFixed(1)},${sy(p.mean_visual_distance).toFixed(1)}`)
      .join(" ");
    add("path", {
      d: linePath,
      fill: "none",
      stroke: "#23477a",
      "stroke-width": 2.4,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    });

    // Points
    for (const p of points) {
      add("circle", {
        cx: sx(p.geo_distance),
        cy: sy(p.mean_visual_distance),
        r: 3.3,
        fill: "#fffdf8",
        stroke: "#23477a",
        "stroke-width": 2,
      });
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    el.segBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    el.canvasLegend.style.visibility = mode === "heatmap" ? "visible" : "hidden";
    drawCanvas();
  }

  function drawCanvas() {
    if (!state.imageEl || !state.result) return;
    const img = state.imageEl;
    const r = state.result;
    const { rows, cols } = r.grid;

    // Fit crisp high-DPI canvas preserving aspect ratio
    const maxW = 920;
    const scale = Math.min(1, maxW / img.naturalWidth);
    const w = Math.round(img.naturalWidth * scale);
    const h = Math.round(img.naturalHeight * scale);
    if (el.canvas.width !== w || el.canvas.height !== h) {
      el.canvas.width = w;
      el.canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    const cw = w / cols;
    const ch = h / rows;

    // Mode overlay
    if (state.viewMode === "heatmap" && state.overlayOpacity > 0) {
      ctx.save();
      ctx.globalAlpha = state.overlayOpacity;
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const idx = row * cols + col;
          const conf = r.piece_confusability[idx];
          ctx.fillStyle = heatColor(conf);
          ctx.fillRect(col * cw, row * ch, cw + 0.5, ch + 0.5);
        }
      }
      ctx.restore();
    } else if (state.viewMode === "clusters" && state.overlayOpacity > 0) {
      const clusterHex = {};
      for (const c of r.clusters) clusterHex[c.cluster_id] = c.hex_color;

      ctx.save();
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const idx = row * cols + col;
          const cid = r.piece_cluster_ids[idx];
          if (state.selectedCluster !== null && cid !== state.selectedCluster) {
            ctx.globalAlpha = 0.72;
            ctx.fillStyle = "#1c1917";
            ctx.fillRect(col * cw, row * ch, cw + 0.5, ch + 0.5);
          } else {
            ctx.globalAlpha = state.selectedCluster !== null ? Math.min(0.45, state.overlayOpacity) : state.overlayOpacity;
            ctx.fillStyle = clusterHex[cid] || "#23477a";
            ctx.fillRect(col * cw, row * ch, cw + 0.5, ch + 0.5);
          }
        }
      }
      ctx.restore();
    } else if (state.selectedCluster !== null) {
      // Dim non-selected clusters even in heatmap/artwork mode
      ctx.save();
      ctx.globalAlpha = 0.68;
      ctx.fillStyle = "#1c1917";
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const idx = row * cols + col;
          if (r.piece_cluster_ids[idx] !== state.selectedCluster) {
            ctx.fillRect(col * cw, row * ch, cw + 0.5, ch + 0.5);
          }
        }
      }
      ctx.restore();
    }

    // Piece cut grid lines
    if (state.showGrid) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 253, 248, 0.28)";
      ctx.lineWidth = cols > 35 ? 0.6 : 1.0;
      ctx.beginPath();
      for (let c = 1; c < cols; c++) {
        const x = Math.round(c * cw) + 0.5;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
      }
      for (let row = 1; row < rows; row++) {
        const y = Math.round(row * ch) + 0.5;
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Hover outline
    if (state.hoveredPiece !== null && state.hoveredPiece !== state.selectedPiece) {
      const hr = Math.floor(state.hoveredPiece / cols);
      const hc = state.hoveredPiece % cols;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 253, 248, 0.9)";
      ctx.lineWidth = 2;
      ctx.strokeRect(hc * cw + 1, hr * ch + 1, cw - 2, ch - 2);
      ctx.restore();
    }

    // Selected Piece + Visual Look-Alike Twins Overlay
    if (state.selectedPiece !== null) {
      const idx = state.selectedPiece;
      const sr = Math.floor(idx / cols);
      const sc = idx % cols;
      const sx = (sc + 0.5) * cw;
      const sy = (sr + 0.5) * ch;
      const twins = r.piece_lookalikes[idx] || [];

      // Subtle scrim so twin connections pop cleanly
      ctx.save();
      ctx.fillStyle = "rgba(20, 18, 16, 0.32)";
      ctx.fillRect(0, 0, w, h);
      ctx.restore();

      // Re-draw crisp un-dimmed source piece
      ctx.drawImage(
        img,
        (sc / cols) * img.naturalWidth,
        (sr / rows) * img.naturalHeight,
        img.naturalWidth / cols,
        img.naturalHeight / rows,
        sc * cw,
        sr * ch,
        cw,
        ch
      );

      // Draw look-alike twin vectors and boxes
      twins.forEach((twin) => {
        const tx = (twin.col + 0.5) * cw;
        const ty = (twin.row + 0.5) * ch;
        const sim = twin.similarity;

        // Re-draw crisp twin tile
        ctx.drawImage(
          img,
          (twin.col / cols) * img.naturalWidth,
          (twin.row / rows) * img.naturalHeight,
          img.naturalWidth / cols,
          img.naturalHeight / rows,
          twin.col * cw,
          twin.row * ch,
          cw,
          ch
        );

        // Connecting arc
        ctx.save();
        ctx.strokeStyle = `rgba(255, 214, 102, ${0.35 + 0.65 * sim})`;
        ctx.lineWidth = 1.4 + sim * 1.6;
        ctx.beginPath();
        const mx = (sx + tx) / 2;
        const my = (sy + ty) / 2 - Math.min(48, Math.hypot(tx - sx, ty - sy) * 0.14);
        ctx.moveTo(sx, sy);
        ctx.quadraticCurveTo(mx, my, tx, ty);
        ctx.stroke();

        // Twin frame
        ctx.strokeStyle = sim > 0.7 ? "#ffbe3b" : "#f6e05e";
        ctx.lineWidth = 2.2;
        ctx.strokeRect(twin.col * cw + 1, twin.row * ch + 1, cw - 2, ch - 2);
        ctx.restore();
      });

      // Selected piece frame
      ctx.save();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3.2;
      ctx.strokeRect(sc * cw + 1, sr * ch + 1, cw - 2, ch - 2);
      ctx.strokeStyle = "#23477a";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(sc * cw - 1, sr * ch - 1, cw + 2, ch + 2);
      ctx.restore();
    }
  }

  function pieceAtPointer(evt) {
    if (!state.result) return null;
    const rect = el.canvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) / rect.width;
    const y = (evt.clientY - rect.top) / rect.height;
    if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
    const { rows, cols } = state.result.grid;
    const col = Math.min(cols - 1, Math.floor(x * cols));
    const row = Math.min(rows - 1, Math.floor(y * rows));
    return { row, col, idx: row * cols + col };
  }

  function updateInspectorStatus() {
    const statusText = el.inspectorStatus.querySelector(".inspector-hint");
    if (state.selectedPiece !== null && state.result) {
      const idx = state.selectedPiece;
      const { cols } = state.result.grid;
      const row = Math.floor(idx / cols) + 1;
      const col = (idx % cols) + 1;
      const conf = (state.result.piece_confusability[idx] * 100).toFixed(0);
      const twins = state.result.piece_lookalikes[idx] || [];
      const topTwin = twins[0];
      const topInfo = topTwin
        ? `Closest twin: ${(topTwin.similarity * 100).toFixed(0)}% similar, ${(topTwin.geo_distance * 100).toFixed(0)}% board away.`
        : "";
      statusText.textContent = `Piece (${row}, ${col}) · Confusability ${conf}% · ${topInfo}`;
      el.clearSelectionBtn.hidden = false;
    } else if (state.selectedCluster !== null && state.result) {
      statusText.textContent = `Isolating Visual Sorting Pile ${state.selectedCluster + 1}. Click any piece to inspect twins.`;
      el.clearSelectionBtn.hidden = false;
    } else {
      statusText.textContent = "Click any piece on the artwork to reveal its visual twins across the puzzle.";
      el.clearSelectionBtn.hidden = true;
    }
  }

  function updatePiecesReadout() {
    const val = parseInt(el.piecesSlider.value, 10);
    el.piecesOutput.textContent = `${val.toLocaleString()} pieces`;
    el.presetBtns.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.pieces, 10) === val));
  }

  function updatePatternReadout() {
    const p = parseInt(el.patternSlider.value, 10);
    el.patternOutput.textContent = `${100 - p}% Color · ${p}% Pattern`;
  }

  // Event Wiring
  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) selectUploadedFile(file);
    el.fileInput.value = "";
  });

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evName) => {
    el.dropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evName) => {
    el.dropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("drag-over");
    });
  });

  el.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) selectUploadedFile(file);
  });

  el.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeCategory = btn.dataset.category;
      el.tabBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      renderSampleCards();
    });
  });

  el.segBtns.forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.mode));
  });

  el.overlayOpacity.addEventListener("input", () => {
    state.overlayOpacity = parseInt(el.overlayOpacity.value, 10) / 100;
    drawCanvas();
  });

  el.toggleGrid.addEventListener("change", () => {
    state.showGrid = el.toggleGrid.checked;
    drawCanvas();
  });

  el.piecesSlider.addEventListener("input", updatePiecesReadout);
  el.patternSlider.addEventListener("input", updatePatternReadout);

  el.presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.piecesSlider.value = btn.dataset.pieces;
      updatePiecesReadout();
      runAnalysis();
    });
  });

  el.reanalyzeBtn.addEventListener("click", () => runAnalysis());

  el.clearSelectionBtn.addEventListener("click", () => {
    state.selectedPiece = null;
    state.selectedCluster = null;
    if (state.result) renderClusterList(state.result.clusters);
    updateInspectorStatus();
    drawCanvas();
  });

  el.clearClusterBtn.addEventListener("click", () => {
    state.selectedCluster = null;
    if (state.result) renderClusterList(state.result.clusters);
    updateInspectorStatus();
    drawCanvas();
  });

  el.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Canvas pointer interactions
  el.canvas.addEventListener("mousemove", (e) => {
    const hit = pieceAtPointer(e);
    if (!hit || !state.result) {
      el.tooltip.hidden = true;
      if (state.hoveredPiece !== null) {
        state.hoveredPiece = null;
        drawCanvas();
      }
      return;
    }

    const r = state.result;
    const conf = (r.piece_confusability[hit.idx] * 100).toFixed(0);
    const pile = r.piece_cluster_ids[hit.idx] + 1;
    const topSim = r.piece_lookalikes[hit.idx]?.[0]?.similarity ?? 0;

    el.tooltip.innerHTML = `Piece (${hit.row + 1}, ${hit.col + 1})<br>Confusability: ${conf}% · Pile ${pile}<br>Top twin match: ${(topSim * 100).toFixed(0)}%`;
    const frameRect = el.canvasFrame.getBoundingClientRect();
    const x = e.clientX - frameRect.left + 14;
    const y = e.clientY - frameRect.top - 12;
    el.tooltip.style.left = `${Math.min(x, frameRect.width - 195)}px`;
    el.tooltip.style.top = `${Math.max(8, Math.min(y, frameRect.height - 68))}px`;
    el.tooltip.hidden = false;

    if (state.hoveredPiece !== hit.idx) {
      state.hoveredPiece = hit.idx;
      drawCanvas();
    }
  });

  el.canvas.addEventListener("mouseleave", () => {
    el.tooltip.hidden = true;
    if (state.hoveredPiece !== null) {
      state.hoveredPiece = null;
      drawCanvas();
    }
  });

  el.canvas.addEventListener("click", (e) => {
    const hit = pieceAtPointer(e);
    if (!hit) return;
    state.selectedCluster = null;
    state.selectedPiece = state.selectedPiece === hit.idx ? null : hit.idx;
    if (state.result) renderClusterList(state.result.clusters);
    updateInspectorStatus();
    drawCanvas();
  });

  // Boot
  updatePiecesReadout();
  updatePatternReadout();
  fetchSamples().catch((err) => showToast(err.message || "Failed to initialize app."));
})();
