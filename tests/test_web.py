"""API tests for the FastAPI web backend."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient

from puzzle_complexity.benchmarks import generate_color_blocks, generate_solid_color
from puzzle_complexity.web.app import app

client = TestClient(app)


def test_index_and_health() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    page = client.get("/")
    assert page.status_code == 200
    assert "Puzzle Complexity Atelier" in page.text


def test_list_and_fetch_sample_images() -> None:
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    samples = resp.json()
    ids = {s["id"] for s in samples}
    assert "swirling_night_sky" in ids
    assert "water_lilies_pond" in ids
    assert "bench_solid" in ids

    img_resp = client.get("/api/samples/swirling_night_sky/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/jpeg"
    assert len(img_resp.content) > 10_000


def test_analyze_sample_endpoint() -> None:
    resp = client.post(
        "/api/analyze/sample",
        json={"sample_id": "swirling_night_sky", "target_pieces": 120, "pattern_weight": 0.35},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 40.0 < data["complexity_score"] < 95.0
    assert data["label"] == "Swirling Night Sky"
    assert len(data["piece_confusability"]) == data["grid"]["actual_pieces"]


def test_analyze_upload_endpoint() -> None:
    buf_solid = io.BytesIO()
    generate_solid_color(320, 240).save(buf_solid, format="PNG")
    buf_solid.seek(0)

    resp_solid = client.post(
        "/api/analyze/upload",
        files={"file": ("solid.png", buf_solid, "image/png")},
        data={"target_pieces": "100", "pattern_weight": "0.35"},
    )
    assert resp_solid.status_code == 200
    solid_score = resp_solid.json()["complexity_score"]

    buf_blocks = io.BytesIO()
    generate_color_blocks(320, 240).save(buf_blocks, format="PNG")
    buf_blocks.seek(0)

    resp_blocks = client.post(
        "/api/analyze/upload",
        files={"file": ("blocks.png", buf_blocks, "image/png")},
        data={"target_pieces": "100", "pattern_weight": "0.35"},
    )
    assert resp_blocks.status_code == 200
    blocks_score = resp_blocks.json()["complexity_score"]

    assert solid_score > 98.0
    assert blocks_score < 45.0


def test_analyze_upload_rejects_invalid_image() -> None:
    resp = client.post(
        "/api/analyze/upload",
        files={"file": ("not_an_image.txt", io.BytesIO(b"hello world"), "text/plain")},
        data={"target_pieces": "100"},
    )
    assert resp.status_code == 400
