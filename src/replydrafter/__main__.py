from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .data import ROOT


def save(name: str, obj: dict) -> None:
    text = json.dumps(obj, indent=1, ensure_ascii=False)
    (ROOT / "results" / name).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def run_inbox(path: str, out: str, db: str) -> None:
    """A CSV with a `message` column in, a CSV of drafts and hand-offs out. Both also go to the queue."""
    from .draft import build_drafter
    from .store import Queue

    with open(path, encoding="utf-8-sig", newline="") as f:
        messages = [r["message"].strip() for r in csv.DictReader(f) if (r.get("message") or "").strip()]
    drafter, queue = build_drafter(), Queue(db)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "status", "message", "intent", "confidence", "reply", "article", "article_title", "reason"]
    drafts = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for m in messages:
            item = queue.get(queue.add(drafter.draft(m)))
            drafts += item["route"] == "draft"
            # A cell that starts with = + - @ would run as a formula in Excel.
            w.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for k, v in item.items()})
            f.flush()
    print(f"{len(messages)} messages: {drafts} drafts waiting for approval, {len(messages) - drafts} for a person. {out}")


def main() -> int:
    p = argparse.ArgumentParser(prog="replydrafter")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the two datasets and make the splits")
    sub.add_parser("models", help="score the classifier and the article search")
    sub.add_parser("answers", help="draft the test inbox with the LLM (resumes if stopped)")
    sub.add_parser("score", help="score the saved drafts, no LLM needed")
    g = sub.add_parser("gate", help="fail if the saved drafts score worse than these floors")
    g.add_argument("--min-good", type=int, required=True)
    g.add_argument("--max-bad", type=int, required=True)
    d = sub.add_parser("draft", help="draft one reply")
    d.add_argument("message")
    r = sub.add_parser("run", help="process an inbox CSV")
    r.add_argument("inbox")
    r.add_argument("--out", default="out/drafts.csv")
    r.add_argument("--db", default="queue.db")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "fetch":
        from .data import prepare

        save("data.json", prepare())
    elif a.cmd == "models":
        from .evaluate import score_models

        save("models.json", score_models())
    elif a.cmd == "answers":
        from .draft import build_drafter
        from .evaluate import draft_inbox

        draft_inbox(build_drafter())
    elif a.cmd == "score":
        from .score import score

        save("score.json", score())
    elif a.cmd == "gate":
        from .score import score

        s = score()["all"]
        ok = s["good_draft"] >= a.min_good and s["bad_draft"] <= a.max_bad
        print(f"{s['good_draft']} good drafts (floor {a.min_good}), {s['bad_draft']} bad (ceiling {a.max_bad}): {'pass' if ok else 'FAIL'}")
        return 0 if ok else 1
    elif a.cmd == "draft":
        from .draft import build_drafter

        got = build_drafter().draft(a.message)
        print(json.dumps({k: v for k, v in got.items() if k not in ("raw", "tokens")}, indent=1, ensure_ascii=False))
    elif a.cmd == "run":
        run_inbox(a.inbox, a.out, a.db)
    return 0


if __name__ == "__main__":
    sys.exit(main())
