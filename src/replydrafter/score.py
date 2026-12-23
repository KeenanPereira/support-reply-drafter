"""Scores the saved drafts. Needs no LLM: the raw replies are replayed through today's checks,
so a change to the rules that makes results worse fails CI."""
from __future__ import annotations

from statistics import median

from .data import KB, ROOT, read_jsonl
from .draft import HANDOFF, MIN_CONFIDENCE, judge
from .search import Bm25

READ = ROOT / "eval" / "read_through.jsonl"
# Assumptions for the business case, all changeable. See the README.
TICKETS, WRITE_MIN, CHECK_MIN = 1000, 3.0, 1.0


def replay(row: dict, message: str, kb: dict[str, dict]) -> dict:
    if row["confidence"] < MIN_CONFIDENCE or row["intent"] in HANDOFF:
        return {"route": "human", "article": None, "reply": ""}
    return judge(message, [kb[i] for i in row["shown"]], row["raw"])


def outcome(item: dict, row: dict, got: dict, read: dict) -> str:
    answerable = bool(item["right_articles"])
    if got["route"] == "human":
        return "handed off, needed no draft" if not answerable else "handed off, could have been drafted"
    right = row["intent"] == item["intent"] and got["article"] in item["right_articles"] and read.get(item["n"], True)
    return "good draft" if right else "bad draft"


def score() -> dict:
    kb_list = read_jsonl(KB)
    kb = {a["id"]: a for a in kb_list}
    inbox = {r["n"]: r for r in read_jsonl(ROOT / "eval" / "inbox.jsonl")}
    rows = read_jsonl(ROOT / "results" / "drafts.jsonl")
    read = {r["n"]: r["ok"] for r in read_jsonl(READ)} if READ.exists() else {}
    bm25 = Bm25([f"{a['title']} {a['title']} {a['body']}" for a in kb_list])
    out: dict = {"model": rows[0]["model"], "read_by_builder": len(read)}
    for name in ("bitext", "own_words", "all"):
        c = {"good draft": 0, "bad draft": 0, "handed off, needed no draft": 0, "handed off, could have been drafted": 0}
        base = answerable = 0
        for row in rows:
            item = inbox[row["n"]]
            if name not in ("all", item["set"]):
                continue
            c[outcome(item, row, replay(row, item["text"], kb), read)] += 1
            answerable += bool(item["right_articles"])
            base += kb_list[int(bm25.scores(item["text"]).argmax())]["id"] in item["right_articles"]
        n = sum(c.values())
        shown = c["good draft"] + c["bad draft"]
        by_hand = TICKETS * WRITE_MIN / 60
        with_tool = TICKETS * (shown * CHECK_MIN + (n - c["good draft"]) * WRITE_MIN) / n / 60
        out[name] = {
            "messages": n,
            "answerable": answerable,
            "drafts_shown": shown,
            **{k.replace(",", "").replace(" ", "_"): v for k, v in c.items()},
            "baseline_right_article_pasted": base,
            "hours_by_hand_per_1000": round(by_hand, 1),
            "hours_with_tool_per_1000": round(with_tool, 1),
            "hours_saved_per_1000_estimate": round(by_hand - with_tool, 1),
        }
    secs = sorted(r["seconds"] for r in rows if "raw" in r)
    out["seconds_per_draft"] = {"median": round(median(secs), 1), "p95": round(secs[max(0, -(-95 * len(secs) // 100) - 1)], 1), "llm_calls": len(secs)}
    return out
