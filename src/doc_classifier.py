"""NLP/DL Document Classification System over 2,225 BBC full-text documents."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize


def train_doc_classifier(project_root: Path) -> dict[str, Any]:
    raw_csv = project_root / "data" / "raw" / "bbc" / "bbc-text.csv"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv).dropna(subset=["category", "text"]).copy()
    df["category"] = df["category"].astype(str).str.strip()
    df["text"] = df["text"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
    )

    vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
    X_tr_mat = vec.fit_transform(X_tr)
    X_te_mat = vec.transform(X_te)

    # Neural MLP classifier on TF-IDF features
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", max_iter=30, early_stopping=True, random_state=42)
    clf.fit(X_tr_mat, y_tr)
    preds = clf.predict(X_te_mat)

    classes = sorted(df["category"].unique().tolist())
    acc = float(accuracy_score(y_te, preds))
    f1 = float(f1_score(y_te, preds, average="macro"))
    cm = confusion_matrix(y_te, preds, labels=classes).tolist()

    X_all = vec.transform(df["text"])
    svd = TruncatedSVD(n_components=3, random_state=42)
    coords = normalize(svd.fit_transform(X_all), norm="l2") * 2.5

    docs_out = [
        {
            "id": idx,
            "category": row.category,
            "preview": row.text[:160],
            "words": len(row.text.split()),
            "xyz": [round(float(coords[idx, 0]), 4), round(float(coords[idx, 1]), 4), round(float(coords[idx, 2]), 4)],
        }
        for idx, row in enumerate(df.itertuples(index=False))
    ]

    with (proc_dir / "doc_mlp.pkl").open("wb") as f:
        pickle.dump({"vectorizer": vec, "classifier": clf, "classes": classes}, f)
    (proc_dir / "docs_manifold.json").write_text(json.dumps(docs_out, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "total_documents": len(df),
        "classes": classes,
        "class_counts": dict(Counter(df["category"].tolist())),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "confusion_matrix": cm,
        "vocab_size": len(vec.vocabulary_),
    }
    (proc_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class DocClassifier:
    def __init__(self, proc_dir: Path) -> None:
        with (proc_dir / "doc_mlp.pkl").open("rb") as f:
            b = pickle.load(f)
        self.vec: TfidfVectorizer = b["vectorizer"]
        self.clf: MLPClassifier = b["classifier"]
        self.feat_names = np.array(self.vec.get_feature_names_out())

    def classify(self, text: str) -> dict[str, Any]:
        X = self.vec.transform([text])
        probs = self.clf.predict_proba(X)[0]
        best = int(np.argmax(probs))

        # Extract top TF-IDF terms present in this document
        nz = X.nonzero()[1]
        weights = sorted([(float(X[0, i]), str(self.feat_names[i])) for i in nz], reverse=True)
        top_terms = [{"term": t, "tfidf": round(w, 4)} for w, t in weights[:10]]

        return {
            "category": str(self.clf.classes_[best]),
            "confidence": round(float(probs[best]), 4),
            "probabilities": {str(c): round(float(p), 4) for c, p in zip(self.clf.classes_, probs)},
            "top_terms": top_terms,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_doc_classifier(root), indent=2))
