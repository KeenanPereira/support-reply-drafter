"""Measures each step on held-out messages: intents, article search, then whole drafts."""
from __future__ import annotations

import json
import re
import time

from .classify import IntentClassifier, TfidfClassifier, threshold_for
from .data import CACHE, KB, ROOT, read_jsonl, write_jsonl
from .draft import HANDOFF, MIN_CONFIDENCE, judge
from .embed import FastEmbedder
from .search import ArticleSearch

MAP = json.loads((ROOT / "eval" / "article_map.json").read_text(encoding="utf-8"))


INBOX = ROOT / "eval" / "inbox.jsonl"
DRAFTS = ROOT / "results" / "drafts.jsonl"


def right_articles(text: str, intent: str) -> list[str]:
    """The articles that answer this message, or [] when none does."""
    for e in MAP["exceptions"]:
        if e["intent"] == intent and re.search(e["if_text_matches"], text, re.I):
            return e["articles"]
    return MAP["articles"].get(intent, [])


def score_models() -> dict:
    train, dev, test = (read_jsonl(CACHE / f"{n}.jsonl") for n in ("train", "dev", "test"))
    own_dev, own_test = (read_jsonl(ROOT / "eval" / f"own_words_{n}.jsonl") for n in ("dev", "final"))
    emb = FastEmbedder()
    clf, base = IntentClassifier(emb).fit(train), TfidfClassifier().fit(train)
    own_dev_pred = clf.predict([r["text"] for r in own_dev])
    out: dict = {
        "train_messages": len(train),
        "confidence_threshold": threshold_for(own_dev_pred, [r["intent"] for r in own_dev], 0.9),
        "threshold_set_on": "54 own-words dev messages: the lowest cut-off where 90% of those kept are right",
    }
    preds = {}
    for name, rows in (("bitext_test", test), ("own_words_final", own_test)):
        start = time.perf_counter()
        p = preds[name] = clf.predict([r["text"] for r in rows])
        ms = (time.perf_counter() - start) * 1000 / len(rows)
        b = base.predict([r["text"] for r in rows])
        kept = [(x, r) for (x, c), r in zip(p, rows) if c >= MIN_CONFIDENCE]
        out[name] = {
            "messages": len(rows),
            "tfidf_right": sum(x == r["intent"] for (x, _), r in zip(b, rows)),
            "embedding_right": sum(x == r["intent"] for (x, _), r in zip(p, rows)),
            "kept_above_threshold": len(kept),
            "kept_right": sum(x == r["intent"] for x, r in kept),
            "ms_per_message": round(ms, 1),
            "mistakes": [[r["text"], r["intent"], x, round(c, 2)] for (x, c), r in zip(p, rows) if x != r["intent"]],
        }
    search = ArticleSearch(read_jsonl(KB), emb)
    for name, rows in (("bitext_test", test), ("own_words_final", own_test)):
        ask = [(r, p[0]) for r, p in zip(rows, preds[name]) if r["intent"] not in HANDOFF]
        res = out[name]["article_search"] = {"messages_an_article_answers": len(ask)}
        for label, mode, use in (("keyword_alone", "keyword", 0), ("meaning_alone", "meaning", 0),
                                 ("keyword_plus_intent", "keyword", 1), ("meaning_plus_intent", "meaning", 1),
                                 ("both_plus_intent", "hybrid", 1)):
            first = top3 = 0
            found = search.search_many([(r["text"], i if use else "") for r, i in ask], 3, mode)
            for (r, _), arts in zip(ask, found):
                gold, ids = right_articles(r["text"], r["intent"]), [a["id"] for a in arts]
                first += ids[0] in gold
                top3 += bool(set(ids) & set(gold))
            res[label] = {"first": first, "in_top_3": top3}
    return out


def build_inbox(per_intent: int = 4, skip: int = 4) -> list[dict]:
    """The test inbox: 4 Bitext test messages and 2 own-words messages for each intent. The first
    `skip` of each intent were used in run 1 and shaped the design, so they are not used again."""
    rows, count = [], {}
    for r in read_jsonl(CACHE / "test.jsonl"):
        count[r["intent"]] = count.get(r["intent"], 0) + 1
        if skip < count[r["intent"]] <= skip + per_intent:
            rows.append({"set": "bitext", **r})
    rows += [{"set": "own_words", **r} for r in read_jsonl(ROOT / "eval" / "own_words_final.jsonl")]
    return [{"n": i + 1, **r, "right_articles": right_articles(r["text"], r["intent"])} for i, r in enumerate(rows)]


def draft_inbox(drafter) -> None:
    """Drafts the whole test inbox. Saves after every message, so it can be stopped and resumed."""
    if not INBOX.exists():
        write_jsonl(INBOX, build_inbox())
    done = {r["n"] for r in read_jsonl(DRAFTS)} if DRAFTS.exists() else set()
    for r in read_jsonl(INBOX):
        if r["n"] in done:
            continue
        got = drafter.draft(r["text"])
        got.pop("message")
        with open(DRAFTS, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"n": r["n"], "model": drafter.llm.model, **got}, ensure_ascii=False) + "\n")
