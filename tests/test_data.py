import json
import random

from replydrafter.data import KB, SAMPLE, fill, read_jsonl, split
from replydrafter.draft import HANDOFF
from replydrafter.data import ROOT


def test_slots_are_filled():
    out = fill("cancel {{Order Number}} for {{Person Name}}", random.Random(1))
    assert "{{" not in out and "#" in out


def test_near_copies_of_test_messages_are_not_trained_on():
    rows = [{"text": f"{w} please cancel the order {i}", "intent": "c"} for i, w in enumerate(["now"] * 6)]
    rows += [{"text": t, "intent": "c"} for t in ("I changed my mind", "do not ship it", "stop the parcel", "undo my purchase")]
    train, dev, test, info = split(rows, dev_n=2, test_n=3, train_n=50)
    held = {r["text"] for r in dev + test}
    assert not held & {r["text"] for r in train}
    assert info["pool"] == len(train) + info["dropped_as_near_copies"]


def test_committed_files_agree():
    kb = {a["id"] for a in read_jsonl(KB)}
    gold = json.loads((ROOT / "eval" / "article_map.json").read_text(encoding="utf-8"))
    intents = {r["intent"] for r in read_jsonl(SAMPLE)}
    assert len(intents) == 27
    assert set(gold["articles"]) | set(HANDOFF) == intents and not set(gold["articles"]) & set(HANDOFF)
    assert all(set(ids) <= kb for ids in gold["articles"].values())
    assert all(set(e["articles"]) <= kb for e in gold["exceptions"])
    assert not any("[" in a["body"] for a in read_jsonl(KB))
