"""Finds help articles by keyword (BM25) and by meaning (embeddings), then merges the two lists."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOP = set("a an and are as at be but by can could do does for from have how i if in is it me my of on or our "
           "the this to we what when where will with you your need want help please".split())


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+|\d+", text.lower().replace("'", "")):
        if w not in STOP:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


class Bm25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.tf = [Counter(words(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for w in words(query):
            if w not in self.idf:
                continue
            for i, t in enumerate(self.tf):
                f = t.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


GENERAL_FIRST = 0.01  # set on dev messages, see docs/decisions.md


class ArticleSearch:
    def __init__(self, kb: list[dict], embedder):
        self.kb = kb
        self.embedder = embedder
        self.bm25 = Bm25([f"{a['title']} {a['title']} {a['body']}" for a in kb])
        # Long titles are mostly special cases ("Can I return a product if it was bought with a
        # gift card?"). Each word in the title costs a little, so the general article wins a near-tie.
        self.title_words = np.array([len(words(a["title"])) for a in kb])
        self.vec = embedder.embed([f"{a['title']} {a['body']}" for a in kb])

    def search_many(self, asks: list[tuple[str, str]], k: int = 3, mode: str = "meaning") -> list[list[dict]]:
        """`asks` are (message, intent). The intent ("get_refund") joins the query in plain
        words, which steadies the search against typos and slang."""
        qs = [f"{intent.replace('_', ' ')} {text}".strip() for text, intent in asks]
        fused = np.zeros((len(qs), len(self.kb)))
        each = []
        if mode in ("keyword", "hybrid"):
            each.append(np.array([self.bm25.scores(q) for q in qs]))
        if mode in ("meaning", "hybrid"):
            each.append(self.embedder.embed(qs) @ self.vec.T - GENERAL_FIRST * self.title_words)
        for scores in each:
            rank = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1)
            fused += 1 / (10 + rank)
        return [[self.kb[i] for i in row[:k]] for row in np.argsort(-fused, axis=1, kind="stable")]

    def search(self, text: str, intent: str = "", k: int = 3, mode: str = "meaning") -> list[dict]:
        return self.search_many([(text, intent)], k, mode)[0]
