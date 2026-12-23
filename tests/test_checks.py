import pytest

from replydrafter.checks import problems

RETURNS = {"id": "HC-04", "title": "What is your return policy?", "body": "Our return policy allows you to return products within 30 days of purchase for a full refund, provided they are in their original condition and packaging."}
GOOD = "You can return products within 30 days of purchase for a full refund, provided they are in their original condition and packaging."


def test_a_reply_from_the_article_passes():
    assert problems(GOOD, RETURNS, "can I send this back") == []


@pytest.mark.parametrize("reply, why", [
    (GOOD.replace("30", "60"), "number"),
    ("We have refunded your purchase in full, within 30 days of purchase, in original condition.", "already done"),
    ("Your return has been processed for a full refund within 30 days of purchase.", "already done"),
    (GOOD + " See www.shop.com/returns for the return policy.", "made-up link"),
    ("Our courier collects heavy furniture free every Tuesday morning across Scotland and Wales.", "does not say"),
    ("Return products.", "too short"),
    ("You can return products within 30 days of purchase for a full", "cut off"),
])
def test_a_bad_reply_is_caught(reply, why):
    assert any(why in p for p in problems(reply, RETURNS, "can I send this back"))


def test_a_name_only_the_customer_used_is_not_confirmed():
    pay = {"id": "HC-02", "title": "What payment methods do you accept?", "body": "We accept major credit cards, debit cards, and PayPal as payment methods for online orders."}
    bad = "Yes, Apple Pay is accepted as a payment method for online orders."
    assert any("Apple" in p for p in problems(bad, pay, "Is Apple Pay OK?"))
    assert problems("Yes, we accept PayPal as a payment method for online orders.", pay, "paypal?") == []


def test_a_number_from_the_customer_is_allowed():
    order = {"id": "HC-05", "title": "Can I cancel my order?", "body": "You can cancel your order if it has not been shipped yet."}
    assert problems("You can cancel order 51220 if it has not been shipped yet.", order, "cancel order #51220") == []
