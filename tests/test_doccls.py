"""Tests for Document Classification System."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200


def test_classify_when_trained() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "doc_mlp.pkl").exists():
        return
    client = TestClient(app)
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["accuracy"] > 0.90

    res = client.post("/api/classify", json={"text": "Stock market shares rallied after central bank quarterly earnings report."})
    assert res.status_code == 200
    assert res.json()["category"] == "business"
