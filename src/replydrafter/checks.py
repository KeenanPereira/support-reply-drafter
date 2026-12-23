"""Rules a draft must pass before an agent sees it. No LLM here, so they can run again in CI."""
from __future__ import annotations

import re

from .search import words

# Polite glue that needs no source.
COURTESY = set(words(
    "hi hello dear thank thanks sorry apologise apologize understand happy glad assist assistance help let know "
    "question questions further please feel free contact reach out best regards team customer support reply here "
    "would like want need may should just also any more information hear inconvenience caused appreciate us "
    "touch request guide process who they their "
    "looking following steps sure certainly yes no not them they it's there that you're you'll you've we're we'll"
))
DONE = re.compile(
    r"\b(i|we)( have|'ve)? (just |now |already |successfully )?"
    r"(cancel+ed|refunded|updated|changed|processed|sent|reset|issued|added|removed|corrected|emailed|subscribed|unsubscribed)\b"
    r"|\b(has|have) (now |already |successfully )*been (cancel+ed|refunded|updated|changed|processed|sent|reset|issued|shipped|added|removed|unsubscribed)\b",
    re.I,
)
MIN_BACKED = 0.6
DAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}


def unsourced_names(reply: str, article: dict) -> list[str]:
    """Capitalised words inside a sentence that the article never uses. This stops "Yes, Apple Pay
    is accepted" when the only place Apple Pay appears is the customer's question."""
    source = f"{article['title']} {article['body']}".lower()
    names = re.findall(r"(?<=[a-z0-9,;:'\"] )'?([A-Z][A-Za-z]+)", reply)
    return sorted({n for n in names if n not in DAYS and n.lower() not in source and n != "I"})


def backed_share(reply: str, article: dict, message: str) -> float:
    """How many of the reply's content words come from the article or the customer's message."""
    source = set(words(f"{article['title']} {article['body']} {message}"))
    content = [w for w in words(reply) if w not in COURTESY]
    return sum(w in source for w in content) / len(content) if content else 0.0


def problems(reply: str, article: dict, message: str) -> list[str]:
    out = []
    if len(reply.split()) < 8:
        out.append("too short")
    if reply.strip() and reply.strip()[-1] not in ".!?":
        out.append("cut off")
    source = f"{article['title']} {article['body']} {message}"
    extra = set(re.findall(r"\d+", reply)) - set(re.findall(r"\d+", source))
    if extra:
        out.append("number not in the article: " + ", ".join(sorted(extra)))
    names = unsourced_names(reply, article)
    if names:
        out.append("name not in the article: " + ", ".join(names))
    if DONE.search(reply) and not DONE.search(article["body"]):
        out.append("says something was already done")
    if re.search(r"https?://|www\.|\S+@\S+|\[[^\]]+\]", reply):
        out.append("made-up link, address or blank")
    if backed_share(reply, article, message) < MIN_BACKED:
        out.append("too much that the article does not say")
    return out
