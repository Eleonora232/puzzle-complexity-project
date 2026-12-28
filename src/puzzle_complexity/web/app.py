"""FastAPI web server for the interactive Jigsaw Puzzle Complexity Atelier."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from ..benchmarks import list_builtin_samples, load_builtin_sample
from ..metrics import analyze_image
from ..models import PuzzleConfig

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Jigsaw Puzzle Complexity Engine",
    description="Analyze jigsaw puzzle difficulty from geospatial distance vs. color and pattern similarity.",
    version="0.1.0",
)


class SampleAnalyzeRequest(BaseModel):
    sample_id: str
    target_pieces: int = Field(default=500, ge=16, le=3000)
    pattern_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    similarity_sigma: float = Field(default=10.5, gt=1.0, le=50.0)


@lru_cache(maxsize=16)
def _render_sample_jpeg(sample_id: str) -> bytes:
    _, img = load_builtin_sample(sample_id)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/samples")
def get_samples() -> list[dict[str, Any]]:
    """Return built-in gallery artworks and synthetic calibration benchmarks."""
    items = []
    for entry in list_builtin_samples():
        items.append(
            {
                "id": entry.id,
                "title": entry.title,
                "subtitle": entry.subtitle,
                "category": entry.category,
                "expected_feel": entry.expected_feel,
                "image_url": f"/api/samples/{entry.id}/image",
            }
        )
    return items


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: str) -> Response:
    """Serve a built-in gallery artwork or synthetic benchmark image."""
    try:
        data = _render_sample_jpeg(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Sample {sample_id!r} not found.") from exc
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/analyze/sample")
def analyze_sample(req: SampleAnalyzeRequest) -> dict[str, Any]:
    """Analyze a built-in gallery artwork or synthetic benchmark."""
    try:
        entry, img = load_builtin_sample(req.sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Sample {req.sample_id!r} not found.") from exc

    cfg = PuzzleConfig(
        target_pieces=req.target_pieces,
        pattern_weight=req.pattern_weight,
        similarity_sigma=req.similarity_sigma,
    )
    result = analyze_image(img, cfg)
    payload = result.to_dict()
    payload["label"] = entry.title
    payload["source"] = {"type": "sample", "sample_id": entry.id}
    return payload


@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    target_pieces: int = Form(500),
    pattern_weight: float = Form(0.35),
    similarity_sigma: float = Form(10.5),
) -> dict[str, Any]:
    """Analyze a user-uploaded image."""
    if not (16 <= target_pieces <= 3000):
        raise HTTPException(status_code=422, detail="target_pieces must be between 16 and 3000.")
    if not (0.0 <= pattern_weight <= 1.0):
        raise HTTPException(status_code=422, detail="pattern_weight must be between 0.0 and 1.0.")
    if not (1.0 < similarity_sigma <= 50.0):
        raise HTTPException(status_code=422, detail="similarity_sigma must be between 1 and 50.")

    raw = await file.read()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.") from exc

    cfg = PuzzleConfig(
        target_pieces=target_pieces,
        pattern_weight=pattern_weight,
        similarity_sigma=similarity_sigma,
    )
    result = analyze_image(img, cfg)
    payload = result.to_dict()
    payload["label"] = file.filename or "Uploaded Image"
    payload["source"] = {"type": "upload", "filename": file.filename}
    return payload


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def run_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
