# Document Classification System

> Roadmap #36 (Advanced, Priority 4/5) — Neural MLP (`128-64 ReLU`) Document Classification System over **BBC full-text documents** (`yufengdev/bbc-fulltext-and-category`), with keyphrase attribution and a **Three.js 3D Semantic Topic Manifold**.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.doc_classifier
uvicorn app:app --host 127.0.0.1 --port 8013
```

## Run Tests
```bash
python -m pytest -v
```
