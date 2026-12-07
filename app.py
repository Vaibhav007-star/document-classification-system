"""FastAPI backend for Document Classification System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.doc_classifier import DocClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Document Classification System", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_CLF: DocClassifier | None = None


def get_clf() -> DocClassifier:
    global _CLF
    if _CLF is None:
        if not (PROC_DIR / "doc_mlp.pkl").exists():
            raise HTTPException(status_code=503, detail="Model not trained yet.")
        _CLF = DocClassifier(PROC_DIR)
    return _CLF


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=25000)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics() -> Any:
    return json.loads((PROC_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/api/manifold")
def manifold() -> Any:
    return json.loads((PROC_DIR / "docs_manifold.json").read_text(encoding="utf-8"))


@app.post("/api/classify")
def classify(req: ClassifyRequest) -> dict[str, Any]:
    return get_clf().classify(req.text)
