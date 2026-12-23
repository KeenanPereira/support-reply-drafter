"""What does the customer want? One of 27 intents, with a confidence."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .embed import cached


class IntentClassifier:
    """Logistic regression on bge-small embeddings."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.model = LogisticRegression(C=10, max_iter=1000)

    def fit(self, rows: list[dict]) -> "IntentClassifier":
        self.model.fit(cached(self.embedder, [r["text"] for r in rows]), [r["intent"] for r in rows])
        return self

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        p = self.model.predict_proba(self.embedder.embed(texts))
        best = p.argmax(axis=1)
        return [(str(self.model.classes_[b]), float(p[i, b])) for i, b in enumerate(best)]


class TfidfClassifier:
    """The baseline: word counts, no embeddings."""

    def __init__(self):
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=1000))

    def fit(self, rows: list[dict]) -> "TfidfClassifier":
        self.model.fit([r["text"] for r in rows], [r["intent"] for r in rows])
        return self

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        p = self.model.predict_proba(texts)
        best = p.argmax(axis=1)
        return [(str(self.model.classes_[b]), float(p[i, b])) for i, b in enumerate(best)]


def threshold_for(pred: list[tuple[str, float]], gold: list[str], target: float = 0.98) -> float:
    """The lowest confidence at which the messages kept are right at least `target` of the time."""
    conf = np.array([c for _, c in pred])
    right = np.array([p == g for (p, _), g in zip(pred, gold)])
    for t in np.arange(0.0, 0.96, 0.05):
        keep = conf >= t
        if keep.any() and right[keep].mean() >= target:
            return round(float(t), 2)
    return 0.95
