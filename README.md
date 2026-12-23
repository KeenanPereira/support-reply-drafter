# Grounded Support Reply Drafts

**For the support team lead at an online shop.** Agents answer the same questions all day: read the message, find the help article, retype it as a friendly reply. This does the first pass. It works out what the customer wants, finds the help article, writes a short reply from it with the article cited, and puts it in a queue for an agent to approve. Messages it is unsure about go straight to a person. Nothing is ever sent automatically.

**On 162 held-out messages it showed 46 drafts, and 39 of them (85%) were right with the right article cited.** At 1,000 tickets a day that would save about 7 hours of writing a day (an estimate, worked out below).

## Results

Measured on 23 Dec 2026 on a laptop CPU (Intel i7-1355U, no GPU). The replies come from **Phi-3 mini** (Microsoft, 3.8 billion parameters, 4-bit), running locally.

| | Simple baseline | This tool |
|---|---|---|
| Replies shown to the agent | an article for all 162 | 46 drafts, 116 passed to a person |
| Right, among those shown | 37 of 162 (23%), keyword search's top article pasted in | **39 of 46 (85%)** |
| Messages no article answers | all 60 get a wrong article | **all 60 went to a person** |
| Knows what the customer wants, Bitext messages | 1,069 of 1,080 (word counts) | 1,074 of 1,080 |
| Knows what the customer wants, plainer messages | 23 of 54 (word counts) | 42 of 54, and 33 of the 34 it was sure about |
| Right article found first, Bitext messages | 267 of 680 (keywords) | 618 of 680 |
| Time per draft | none | 9 s median, 38 s at the 95th percentile |

What the numbers say:

- **It is careful, not complete.** An article could have answered 102 of the messages, and 39 got a good draft. The other 56 it could have drafted went to a person, and 7 got a poor draft.
- **The small model is why.** Phi-3 said "the article does not answer this" for 34 of those 56 messages, and for 29 of the 34 it was looking at the right article. A stronger model should close part of that gap, but I have not measured one.
- **The seven poor drafts:** four listed only express shipping when asked for all the choices, one left out the delivery time, one told a customer their order had not shipped (nobody knows that), and one added a promise about opened boxes.
- **Bitext alone would flatter this.** Its messages are built from templates, and simple word counts get 99% on them. On 54 plainer messages written by the builder, word counts drop to 43% and this classifier to 78%. That is why it has a confidence cut-off.
- **This is the second design.** In the first, the LLM chose among three articles and 52 of 83 drafts were good (63%). Reading those drafts led to the changes in [`docs/decisions.md`](docs/decisions.md), and the numbers above are from messages that were not used in that run.

A draft counts as right only if the intent and the article are right, it passes every check, and it holds up when read against the article. Claude, which built this, did that reading. Every message, reply and verdict is in [`eval/inbox.jsonl`](eval/inbox.jsonl), [`results/drafts.jsonl`](results/drafts.jsonl) and [`eval/read_through.jsonl`](eval/read_through.jsonl).

## Business case (estimate)

Nobody has used this at work. The share of right drafts is measured. Everything else is my assumption, so change it to fit your team.

| Assumption | Value |
|---|---|
| Tickets a day | 1,000 |
| Time to find the article and write a reply | 3 minutes |
| Time to check a draft | 1 minute, on every draft shown |
| Messages that get a draft (measured) | 46 of 162 |
| Drafts that are right (measured) | 39 of 46 |
| When a draft is wrong or missing | the reply is written by hand, the full 3 minutes |

By hand: 1,000 x 3 minutes = 50 hours. With the tool: about 284 drafts checked at 1 minute each, plus 759 replies written by hand = 42.7 hours. **Saved: about 7 hours a day (estimate).** The minutes are not from a published source. The sum assumes the agent spots every wrong draft, and that real tickets are spread evenly over the 27 kinds of request, as they are in this test. A shop with more "where is my order" messages would see a different figure.

At 9 seconds a draft, this laptop could keep up with 1,000 tickets a day.

## How it works

```mermaid
flowchart LR
  M[Message] --> C[Work out what they want] --> S{Sure enough?}
  S -- no --> P[A person]
  S -- yes --> H{On the 'always a person' list?}
  H -- yes --> P
  H -- no --> F[Find the help article] --> L[LLM writes a reply from it] --> K{Passes the checks?}
  K -- no --> P
  K -- yes --> Q[Approval queue, article cited]
```

- **Intent:** bge-small embeddings and logistic regression, 27 intents. Below 0.65 confidence it goes to a person.
- **Always a person:** complaints, payment problems, refund status and seven more, listed with reasons in [`config/handoff.json`](config/handoff.json).
- **Search:** by meaning, over 87 help articles, with a small preference for general articles over special cases.
- **LLM:** sees one article, and returns its id and a reply as JSON, or "none".
- **Checks, in plain code:** numbers, names and links that are not in the article, claims such as "I have cancelled your order", cut-off text, and replies that stray from the article.
- **CI** runs the tests and replays the saved LLM replies through the checks on every push. It fails if fewer than 39 drafts are good or more than 7 are bad.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"

pytest
python -m replydrafter gate --min-good 39 --max-bad 7    # re-score the saved drafts, no LLM needed
```

Drafting needs an LLM behind any OpenAI-compatible chat API. Set three variables, and swap providers by changing them:

```bash
export LLM_BASE_URL=http://127.0.0.1:8089/v1   # for example a llama.cpp server
export LLM_API_KEY=none
export LLM_MODEL=phi-3-mini

python -m replydrafter run data/sample/inbox.csv     # a CSV of messages in, a CSV of drafts out
python -m replydrafter draft "how do i reset my password"
uvicorn replydrafter.api:app       # POST /draft, GET /queue, POST /queue/{id} to approve or reject
```

Out of the box it trains on the 1,080-message sample. For the full set and the full test:

```bash
python -m replydrafter fetch      # 19 MB from Hugging Face, no login
python -m replydrafter models     # intent and search scores
python -m replydrafter answers    # drafts the test inbox, resumes if stopped. Move results/drafts.jsonl away first
python -m replydrafter score
```

## Limits

- **No real tickets.** Bitext's messages are partly machine-made, and the plainer ones were written by Claude. Real customers are messier, so expect more hand-offs.
- **One message, one question.** It has no conversation history, no attachments and does not split a message that asks two things.
- **It cannot look anything up.** It has no access to orders, so "where is my order?" gets instructions, not an answer.
- **The checks miss some errors.** They compare words, not meaning, which is why an agent approves every draft.
- **A small test, judged by its builder.** 46 drafts, read by the same AI that built the tool. The expected article for each intent was also set by hand.
- **CI does not re-run the LLM.** It guards the rules, not the prompt or the search.
- **No login on the API.** It runs locally. Add authentication before putting it on a network.
- **English only, and no live demo.**

## Sources and licences

| Source | What is used | Licence |
|---|---|---|
| [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Messages and intents. The replies in it are not used | [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/), which also covers the messages in `data/sample/messages.jsonl`, `eval/inbox.jsonl`, `results/models.json` and `results/run-1`. Blanks such as `{{Order Number}}` were filled with made-up values |
| [MakTek customer support FAQs](https://huggingface.co/datasets/MakTek/Customer_support_faqs_dataset) | 87 help articles in `data/kb.jsonl`, duplicates removed | Apache-2.0 |

Models: `bge-small-en-v1.5` (MIT), Phi-3 mini (MIT). Libraries: scikit-learn, fastembed, NumPy, FastAPI, httpx, pytest.

What was chosen, what was turned down and why: [`docs/decisions.md`](docs/decisions.md).

Built with Claude Code. Part of my builds: https://www.keenan-pereira.in/builds/
