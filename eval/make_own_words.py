"""108 messages in a different style from Bitext, four per intent, written by the builder (Claude).

DEV (two per intent) was written before any model was scored and is used to set the
confidence threshold. TEST (two per intent) was written after seeing the DEV scores but before
the threshold, prompt or checks existed, and is only used for the final score."""
from replydrafter.data import ROOT, write_jsonl

DEV = {
    "cancel_order": ["Bought the wrong kettle ten minutes ago, stop it before it ships please", "Hi, I no longer want order 88213. Can you call it off?"],
    "change_order": ["I put two lamps in my order but only meant one, can you fix that?", "Could you swap the blue shirt in order 51220 for the green one?"],
    "change_shipping_address": ["We moved last week and my parcel is still going to the old flat", "I typed the wrong house number at checkout, the parcel needs to go to 14 not 41"],
    "check_cancellation_fee": ["If I back out now, will you charge me anything?", "Is there a penalty for ending my plan early?"],
    "check_invoice": ["Where can I look at last month's bill?", "I'd like to go over the charges on my March invoice"],
    "check_payment_methods": ["Do you take Amex?", "Can I pay with PayPal or is it cards only?"],
    "check_refund_policy": ["How many days do I have to send something back and get my money?", "In which situations do you give people their money back?"],
    "complaint": ["This is the third time you've let me down. I'm really unhappy with how I was treated", "Your courier was rude to my mother and I want this taken seriously"],
    "contact_customer_service": ["What number do I ring for support, and when are you open?", "Is there an email I can write to for help?"],
    "contact_human_agent": ["Stop sending me bot replies, let me talk to a real person", "Can someone human look at this please"],
    "create_account": ["I'm new here, how do I sign up?", "How can my husband get his own login with you?"],
    "delete_account": ["Please erase my profile, I won't be shopping here again", "How do I close my account for good?"],
    "delivery_options": ["Do you do next-day or only standard post?", "What are the different ways you can ship to me?"],
    "delivery_period": ["If I order today, will it be here by Friday?", "How many days does a parcel normally take?"],
    "edit_account": ["I got married and need my surname updated on my profile", "My phone number has changed, where do I update it?"],
    "get_invoice": ["My accountant needs a copy of the bill for order 60418, can you send it?", "Please email me a PDF invoice for my last purchase"],
    "get_refund": ["The jacket doesn't fit. I want my money back", "I returned nothing yet but I'd like to be paid back for the broken mug"],
    "newsletter_subscription": ["How do I get your weekly emails with the offers?", "Please take me off your mailing list"],
    "payment_issue": ["My card keeps getting declined at checkout", "I was charged twice for the same thing"],
    "place_order": ["I'd like to buy three of the desk lamps, how do I go about it?", "How do I check out with the things in my basket?"],
    "recover_password": ["I'm locked out, forgot my login details", "The PIN for my profile has slipped my mind"],
    "registration_problems": ["The sign-up form keeps throwing an error when I press submit", "I never got the confirmation email after registering so I can't finish"],
    "review": ["The headphones are great, where can I say so?", "How do I rate the chair I bought?"],
    "set_up_shipping_address": ["I want to save my office as a second place to deliver to", "Where do I put in my address for the first time?"],
    "switch_account": ["I'd like to go from the free plan to pro", "Can I downgrade to the basic membership?"],
    "track_order": ["Where's my parcel? It was meant to come yesterday", "Any news on when order 33107 has been sent?"],
    "track_refund": ["You said I'd get my money back two weeks ago and I still have nothing", "Has my refund gone through yet?"],
}
TEST = {
    "cancel_order": ["Changed my mind about the rug, order 70415, please don't send it", "My son ordered a console without asking me. How do I undo it?"],
    "change_order": ["Can I add a phone case to the order I made this morning?", "Order 29930 should be size 9, not size 8. Can you sort that?"],
    "change_shipping_address": ["I'll be at my sister's next week, can the box go there instead?", "Wrong postcode on my order, how do I correct where it's going?"],
    "check_cancellation_fee": ["Does it cost anything to call off an order?", "What would I owe you if I ended my membership this month?"],
    "check_invoice": ["I can't work out where my bills are kept on your site", "Show me what I was billed for in October please"],
    "check_payment_methods": ["Is Apple Pay OK?", "Which cards work on your site?"],
    "check_refund_policy": ["Say I don't like it once it arrives, do I get my money back?", "What are your rules on refunds?"],
    "complaint": ["Terrible experience from start to finish, I expect someone to answer for this", "I want to report how badly your team handled my case"],
    "contact_customer_service": ["How do I get hold of your support team?", "Are you lot open on Sundays?"],
    "contact_human_agent": ["Is there an actual person I can chat to?", "I don't want the robot, put me through to someone"],
    "create_account": ["I'd like to register, what do I click?", "Do you have a page where I can open an account?"],
    "delete_account": ["Remove all my details and shut my account", "I want out. How do I get rid of my profile?"],
    "delivery_options": ["Can I pay extra to get it faster?", "What shipping choices do I have?"],
    "delivery_period": ["How long until my stuff arrives once I've paid?", "When would a parcel sent on Monday get to me?"],
    "edit_account": ["The email on my account is an old one, how do I change it?", "My name is spelled wrong on my profile"],
    "get_invoice": ["I need a receipt with VAT on it for order 44871", "Can I download the bill for what I bought last week?"],
    "get_refund": ["Please refund me for the blender, it isn't what I expected", "These shoes are going back, how do I get paid back?"],
    "newsletter_subscription": ["Put me on the list for your news and deals", "Too many marketing emails from you, how do I make them stop?"],
    "payment_issue": ["It took my money but says the payment failed", "Your checkout won't accept my card even though there's money on it"],
    "place_order": ["I found a sofa I like, what's the next step to buy it?", "Can you walk me through ordering from your site?"],
    "recover_password": ["It says my password is wrong and I can't remember it", "How do I get back into my account? I've forgotten the password"],
    "registration_problems": ["I can't register, the page just reloads every time", "It says my email is already taken when I try to sign up but I've never used you"],
    "review": ["I want to tell other buyers how good this tent is", "Where do I put stars and a comment for the kettle?"],
    "set_up_shipping_address": ["How do I add my work address to my account for deliveries?", "I haven't got an address saved yet, where do I enter one?"],
    "switch_account": ["Move me up to the gold tier please", "I'm on pro but I only need the free one now"],
    "track_order": ["Can you tell me where order 90122 has got to?", "It's been four days, has my package left yet?"],
    "track_refund": ["When will the refund you promised land in my bank?", "Still waiting on my 60 dollars back, what's happening with it?"],
}
if __name__ == "__main__":
    for name, group in (("dev", DEV), ("test", TEST)):
        write_jsonl(ROOT / "eval" / f"own_words_{name}.jsonl", [{"text": t, "intent": i} for i, ts in group.items() for t in ts])
