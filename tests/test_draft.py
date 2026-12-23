import pytest
from fastapi.testclient import TestClient

from replydrafter.api import create_app
from replydrafter.classify import IntentClassifier, threshold_for
from replydrafter.draft import HANDOFF, Drafter, judge
from replydrafter.embed import HashEmbedder
from replydrafter.search import ArticleSearch
from replydrafter.store import Queue

KB = [
    {"id": "A", "title": "How can I reset my password?", "body": "Click on the 'Forgot Password' link on the login page and follow the instructions."},
    {"id": "B", "title": "What is your return policy?", "body": "You can return products within 30 days of purchase for a full refund."},
    {"id": "C", "title": "Do you offer gift wrapping?", "body": "Yes, we offer gift wrapping for an additional fee."},
]


class FakeClassifier:
    def __init__(self, intent, confidence=0.9):
        self.got = (intent, confidence)

    def predict(self, texts):
        return [self.got for _ in texts]


class FakeLLM:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def json(self, messages, schema):
        self.calls += 1
        return self.reply, {"prompt": 1, "completion": 1}


GOOD = {"article": "A", "reply": "Click on the 'Forgot Password' link on the login page and follow the instructions."}


def drafter(intent="recover_password", confidence=0.9, reply=GOOD):
    return Drafter(FakeClassifier(intent, confidence), ArticleSearch(KB, HashEmbedder()), FakeLLM(reply))


def test_a_good_draft_carries_its_article():
    got = drafter().draft("I forgot my password")
    assert (got["route"], got["article"], got["article_title"]) == ("draft", "A", KB[0]["title"])


def test_an_unsure_message_goes_to_a_person_without_calling_the_llm():
    d = drafter(confidence=0.3)
    assert d.draft("hmm")["route"] == "human" and d.llm.calls == 0


@pytest.mark.parametrize("intent", sorted(HANDOFF))
def test_handoff_intents_never_reach_the_llm(intent):
    d = drafter(intent=intent)
    got = d.draft("anything")
    assert got["route"] == "human" and got["reason"] == HANDOFF[intent] and d.llm.calls == 0


@pytest.mark.parametrize("raw", [{}, {"article": "none", "reply": ""}, {"article": "Z", "reply": "x"}])
def test_no_article_means_a_person(raw):
    assert judge("hello", KB, raw)["route"] == "human"


def test_a_draft_that_fails_a_check_goes_to_a_person_with_the_reason():
    got = judge("refund", KB, {"article": "B", "reply": "You can return products within 90 days of purchase for a full refund."})
    assert got["route"] == "human" and "90" in got["reason"]


@pytest.mark.parametrize("mode", ["keyword", "meaning", "hybrid"])
def test_search_puts_the_right_article_first(mode):
    assert ArticleSearch(KB, HashEmbedder()).search("reset password", mode=mode)[0]["id"] == "A"


def test_classifier_learns_two_intents(tmp_path, monkeypatch):
    monkeypatch.setattr("replydrafter.embed.CACHE", tmp_path)
    rows = [{"text": t, "intent": i} for t, i in (("reset my password", "p"), ("password lost", "p"), ("refund me", "r"), ("want a refund", "r"))]
    c = IntentClassifier(HashEmbedder()).fit(rows)
    assert [p for p, _ in c.predict(["password", "refund"])] == ["p", "r"]


def test_threshold_is_the_lowest_that_reaches_the_target():
    pred = [("a", 0.2), ("a", 0.5), ("a", 0.9)]
    assert threshold_for(pred, ["b", "a", "a"], 0.9) == 0.25


def test_api_queue_flow():
    api = TestClient(create_app(drafter(), Queue(":memory:")))
    item = api.post("/draft", json={"message": "I forgot my password"}).json()
    assert item["status"] == "waiting for approval" and item["article"] == "A"
    done = api.post(f"/queue/{item['id']}", json={"action": "approve"}).json()
    assert done["status"] == "approved" and done["final_reply"] == item["reply"]
    assert api.post(f"/queue/{item['id']}", json={"action": "reject"}).status_code == 409
    assert api.post("/queue/99", json={"action": "reject"}).status_code == 404
    assert api.post("/draft", json={"message": ""}).status_code == 422
    assert api.get("/queue", params={"status": "waiting for approval"}).json() == []


def test_a_handoff_cannot_be_approved_without_a_written_reply():
    q = Queue(":memory:")
    i = q.add(drafter(intent="complaint").draft("this is awful"))
    with pytest.raises(ValueError):
        q.decide(i, "approve")
    assert q.decide(i, "approve", "I am sorry. I am looking into it.")["status"] == "approved with edits"


def test_inbox_csv_to_drafts_csv(tmp_path, monkeypatch):
    import csv

    from replydrafter import __main__ as cli

    monkeypatch.setattr("replydrafter.draft.build_drafter", lambda: drafter())
    (tmp_path / "in.csv").write_text('message\n"I forgot my password"\n"=1+1"\n', encoding="utf-8")
    cli.run_inbox(str(tmp_path / "in.csv"), str(tmp_path / "new" / "out.csv"), str(tmp_path / "other" / "q.db"))
    rows = list(csv.DictReader(open(tmp_path / "new" / "out.csv", encoding="utf-8-sig")))
    assert [r["article"] for r in rows] == ["A", "A"]
    assert rows[1]["message"] == "'=1+1"
    assert rows[0]["reason"] == ""
