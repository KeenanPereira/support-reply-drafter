# Decisions

What was chosen, what was turned down, and why.

## Data

- **Bitext for the messages.** It is the public support set with clean intent labels and no login. It is built from templates, so 6,250 of 22,654 candidate training messages were near-copies of a test or dev message (character similarity of 0.8 or more). They were dropped. A random split would have let the classifier see its own test.
- **A second test in different words.** Scores on template text say little about real customers. So the builder (Claude) wrote 162 messages in a plainer style: 54 to set the cut-off, 54 for run 1 and 54 fresh ones for the final score. They are still written by the builder, not by customers.
- **MakTek's FAQs as the help centre.** 200 rows hold 89 different questions. Two have blanks such as "[phone number]" in the text and were left out, because a customer should never be sent one. That leaves 87.

## Sorting the messages

- **bge-small embeddings and logistic regression**, against TF-IDF and the same regression. On Bitext they tie. On messages in other words the embeddings get about twice as many right, and that is the reason to use them.
- **A confidence cut-off of 0.65.** It is the lowest cut-off at which 90% of the own-words dev messages kept were right. Set on Bitext alone it would have been 0, because Bitext is too easy to show the need for it.
- **Ten intents always go to a person.** Five because no usable article covers them (phone, email and opening hours have blanks in this help centre), three because the answer sits in the customer's records or needs investigating, and complaints and "let me talk to a human" because drafting an article at those customers is the wrong reply. The list is a config file the team lead owns.

## Finding the article

- **Meaning-based search, with the predicted intent added to the query.** The plan was keyword and meaning merged. On dev messages meaning alone put the right article first for 311 of 360, the merge for 308 and keywords for 271, so the merge was dropped and kept only as an option.
- **Search picks the article, not the LLM.** The first design showed Phi-3 the top three and let it choose. In run 1 the top search hit was right for 76 of the 88 messages that reached the LLM, and Phi-3's choice for only 64. It was drawn to special cases ("Can I return a product if it was on sale?"). Now it sees one article and may only say whether it answers.
- **General articles win near-ties.** Special-case FAQs have long titles, so each title word costs 0.01 of similarity. On dev messages that moved the right article to first place for 302 of 340, from 290. Anything from 0.005 to 0.02 did about the same.

## Writing the draft

- **Phi-3 mini returns JSON with the article's id and the reply.** The schema only allows the id it was shown, or "none", so it cannot cite an article that does not exist.
- **Checks are plain rules, not a second LLM.** They catch new numbers, links, half-finished text, too many words the article does not contain, and claims such as "I have cancelled your order". That last one matters most: the tool has no access to orders, so such a sentence is always false.
- **A failed draft is not retried.** It goes to a person with the reason. At about 10 seconds a call, a retry costs more than it saves.
- **Nothing is ever sent.** Approving a draft only marks it as ready. Connecting a helpdesk is left to whoever deploys it.

- **Names the article never uses are stopped.** In run 1 a customer asked "Is Apple Pay OK?" and the draft said yes. The article lists cards and PayPal only. The first checks counted the customer's own words as support, so it passed. Now a capitalised name must be in the article.

## Two runs, not one

- **Run 1 was weak:** 52 of 83 drafts were good. Reading every draft showed why, and led to the three changes above and to handing contact questions to a person.
- **The final score uses new messages.** Run 1's messages had shaped the design, so they could not score it. The settings were chosen on dev messages and the fixes were then run once on 162 messages, none of them used in run 1. Run 1 is kept in `results/run-1`.
- **What changed:** 39 of 46 drafts were good (85%), up from 63%. The tool also drafts less, 46 messages instead of 83, so the estimated hours saved are about the same. The gain is trust: an agent meets one wrong draft in seven instead of more than one in three.
- **What I did not fix:** Phi-3 said "the article does not answer this" for 34 messages, and for 29 of them the right article was in front of it. Loosening that after seeing the final test would mean tuning on the test. It is the first thing to try next, on dev messages, or with a stronger model.

## Scoring

- **A good draft must pass four tests:** right intent, right article, passes every check, and reads as a true answer when the builder reads it against the article. The first three are code. The fourth is a judgement, saved in `eval/read_through.jsonl` with a note for every fail.
- **The article map was written before any search was run** and the pipeline never reads it.
- **CI replays saved LLM replies** through today's checks. It has no LLM, so it guards the rules and not the prompt.
