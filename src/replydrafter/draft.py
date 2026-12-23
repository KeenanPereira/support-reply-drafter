"""One message in, one queue entry out: a cited draft, or a hand-off with the reason."""
from __future__ import annotations

import json
import time

from .checks import problems
from .data import ROOT

HANDOFF = json.loads((ROOT / "config" / "handoff.json").read_text(encoding="utf-8"))["intents"]
MIN_CONFIDENCE = 0.65  # set on eval/own_words_dev.jsonl, see docs/decisions.md

SYSTEM = (
    "You draft replies for a shop's support agent. If the help article answers the customer, give its id and "
    "write a friendly reply of two or three sentences using only facts from that article. "
    "Tell the customer what they can do. Do not mention the article itself. Never say that you have done something, and never add facts, "
    "links or numbers. If the customer asks about something the article does not mention, "
    "say what the article does say, not yes or no. If the article does not answer the customer, pick \"none\" and leave the reply empty."
)


def prompt(message: str, articles: list[dict]) -> list[dict]:
    listing = "\n".join(f"[{a['id']}] {a['title']} {a['body']}" for a in articles)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Help article:\n{listing}\n\nCustomer message: {message}"},
    ]


def schema(articles: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "article": {"type": "string", "enum": [a["id"] for a in articles] + ["none"]},
            "reply": {"type": "string"},
        },
        "required": ["article", "reply"],
        "additionalProperties": False,
    }


def judge(message: str, articles: list[dict], raw: dict) -> dict:
    """Turns the LLM's raw answer into a draft or a hand-off. CI replays saved answers through this."""
    chosen = next((a for a in articles if a["id"] == raw.get("article")), None)
    reply = " ".join(str(raw.get("reply", "")).split())
    if chosen is None:
        return {"route": "human", "reason": "The model says the help article does not answer this", "article": None, "reply": ""}
    bad = problems(reply, chosen, message)
    if bad:
        return {"route": "human", "reason": "Draft failed a check: " + "; ".join(bad), "article": chosen["id"], "reply": reply}
    return {"route": "draft", "reason": "", "article": chosen["id"], "article_title": chosen["title"], "reply": reply}


class Drafter:
    def __init__(self, classifier, search, llm):
        self.classifier, self.search, self.llm = classifier, search, llm

    def draft(self, message: str) -> dict:
        start = time.perf_counter()
        intent, confidence = self.classifier.predict([message])[0]
        out = {"message": message, "intent": intent, "confidence": round(confidence, 3)}
        if confidence < MIN_CONFIDENCE:
            out |= {"route": "human", "reason": "Not sure what the customer wants", "article": None, "reply": ""}
        elif intent in HANDOFF:
            out |= {"route": "human", "reason": HANDOFF[intent], "article": None, "reply": ""}
        else:
            articles = self.search.search(message, intent, k=1)
            raw, tokens = self.llm.json(prompt(message, articles), schema(articles))
            out |= judge(message, articles, raw)
            out |= {"shown": [a["id"] for a in articles], "raw": raw, "tokens": tokens}
        out["seconds"] = round(time.perf_counter() - start, 2)
        return out


def build_drafter() -> Drafter:
    """The real thing: bge-small, the committed help articles and whatever LLM_BASE_URL points to."""
    from .classify import IntentClassifier
    from .data import KB, read_jsonl, training_rows
    from .embed import FastEmbedder
    from .llm import ChatLLM
    from .search import ArticleSearch

    emb = FastEmbedder()
    return Drafter(IntentClassifier(emb).fit(training_rows()), ArticleSearch(read_jsonl(KB), emb), ChatLLM())
