"""Downloads the two public datasets and cuts them into train, dev and test.

Bitext messages are built from templates, so many are near-copies of each other. A plain
random split would put a near-copy of most test messages in the training set and flatter the
score. Here, training messages that are too similar to a dev or test message are dropped.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
SAMPLE = ROOT / "data" / "sample" / "messages.jsonl"
KB = ROOT / "data" / "kb.jsonl"
SEED = 23
HF = "https://huggingface.co/datasets"
SOURCES = {
    "bitext.csv": (
        f"{HF}/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
        "430d1a89bd93bd1fa23c16f29dd53e73f0087443/"
        "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434",
    ),
    "faqs.jsonl": (
        f"{HF}/MakTek/Customer_support_faqs_dataset/resolve/"
        "858a539411eaeb97cc2c78e3262d067abe8fa240/train_expanded.json",
        "481830f930bc70896449ee8d6a888c08a18e1acce15baf6e92dc29c5cd2689c5",
    ),
}


def fetch() -> None:
    import httpx

    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCES.items():
        path = RAW / name
        if not path.exists():
            r = httpx.get(url, follow_redirects=True, timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"{name}: checksum {got} is not the one this project was measured on")


FILLERS = {
    "order number": lambda r: f"#{r.randint(10000, 99999)}",
    "invoice number": lambda r: f"#{r.randint(10000, 99999)}",
    "person name": lambda r: r.choice(["Asha Rao", "Tom Reed", "Maria Lopez", "Ken Ito"]),
    "refund amount": lambda r: str(r.randint(15, 400)),
    "account type": lambda r: r.choice(["free", "pro", "gold", "standard"]),
    "account category": lambda r: r.choice(["free", "pro", "gold", "standard"]),
    "currency symbol": lambda r: "$",
    "delivery city": lambda r: r.choice(["Leeds", "Austin", "Pune", "Lyon"]),
    "delivery country": lambda r: r.choice(["France", "India", "Canada"]),
}


def fill(text: str, rng: random.Random) -> str:
    """Bitext leaves slots such as {{Order Number}}. Real tickets have values, so invent some."""

    def sub(m: re.Match) -> str:
        make = FILLERS.get(m.group(1).strip().lower())
        return make(rng) if make else m.group(1).strip().lower()

    return " ".join(re.sub(r"\{\{(.+?)\}\}", sub, text).split())


def load_messages() -> list[dict]:
    rng = random.Random(SEED)
    seen, out = set(), []
    with open(RAW / "bitext.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = " ".join(row["instruction"].lower().split())
            if key in seen:
                continue
            seen.add(key)
            out.append({"text": fill(row["instruction"], rng), "intent": row["intent"]})
    return out


def split(rows: list[dict], dev_n: int = 20, test_n: int = 40, train_n: int = 300, too_close: float = 0.8):
    """Per intent: test_n, dev_n, then up to train_n that are not near-copies of either."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    rng = random.Random(SEED)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["intent"], []).append(r)
    test, dev, pool = [], [], []
    for intent in sorted(by):
        items = by[intent][:]
        rng.shuffle(items)
        test += items[:test_n]
        dev += items[test_n : test_n + dev_n]
        pool += items[test_n + dev_n :]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
    p = vec.fit_transform([r["text"].lower() for r in pool])
    held = vec.transform([r["text"].lower() for r in test + dev])
    nearest = np.concatenate([(p[i : i + 2000] @ held.T).max(axis=1).toarray().ravel() for i in range(0, p.shape[0], 2000)])
    kept: dict[str, list[dict]] = {}
    for r, s in zip(pool, nearest):
        if s < too_close:
            kept.setdefault(r["intent"], []).append(r)
    train = [r for i in sorted(kept) for r in kept[i][:train_n]]
    info = {
        "unique_messages": len(rows),
        "pool": len(pool),
        "dropped_as_near_copies": int((nearest >= too_close).sum()),
        "train": len(train),
        "smallest_intent_in_train": min(len(kept.get(i, [])[:train_n]) for i in by),
        "dev": len(dev),
        "test": len(test),
    }
    return train, dev, test, info


def build_kb() -> list[dict]:
    """The 200 FAQ rows hold 89 different questions. Keep one of each, and leave out the two
    whose text still has blanks such as [phone number], which no customer should be sent."""
    seen, out = set(), []
    for line in (RAW / "faqs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        q = j["question"].strip()
        if q in seen:
            continue
        seen.add(q)
        out.append({"id": f"HC-{len(out) + 1:02d}", "title": q, "body": j["answer"].strip()})
    return [a for a in out if "[" not in a["body"]]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def prepare() -> dict:
    fetch()
    write_jsonl(KB, build_kb())
    train, dev, test, info = split(load_messages())
    for name, rows in (("train", train), ("dev", dev), ("test", test)):
        write_jsonl(CACHE / f"{name}.jsonl", rows)
    per: dict[str, int] = {}
    sample = []
    for r in train:
        per[r["intent"]] = per.get(r["intent"], 0) + 1
        if per[r["intent"]] <= 40:
            sample.append(r)
    write_jsonl(SAMPLE, sample)
    return info


def training_rows() -> list[dict]:
    full = CACHE / "train.jsonl"
    return read_jsonl(full if full.exists() else SAMPLE)
