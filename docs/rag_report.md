# RAG report (Part D)

## 1. Chunking
- Section chunker: **12** chunks (one per policy P01-P12, each keeps its policy ID).
- Fixed-size chunker (200 characters): **15** chunks.

Three fixed-size chunks that begin or end in the middle of a word or sentence:

- `F002` (characters 200-400): ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
- `F003` (characters 400-600): 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'
- `F004` (characters 600-800): 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'

Cutting at a fixed length splits a rule from its number or condition (for example a threshold from the policy it belongs to), and a half chunk can match a query by accident while missing the part that answers it. Section chunks keep each rule whole with its ID, which is why the retrieval comparison below favours them.

## 2. Embeddings and cosine similarity
Section matrix (12, 384), fixed matrix (15, 384) (both 384 columns, asserted). `cosine_sim` (dot product over magnitudes) checked against sklearn on 30 vector pairs: largest absolute difference **1.79e-07** (limit 1e-6).

## 3. Store
Section chunks saved to `data/processed/policy_store.jsonl` as plain JSON lines (chunk_id, text, vector); 12 entries. `retrieve(query, k=3, store=...)` embeds the query with the same model and ranks all chunks by `cosine_sim`.

## 4. Retrieval evaluation (12 labelled questions)
For fixed-size chunks a hit means the chunk's text overlaps the correct policy section. Keyword baseline: number of distinct query words (stop words removed) found in the chunk; ties go to the earlier policy; chunks with score 0 are not returned.

| method | hit@1 | hit@3 |
|---|---|---|
| Section chunks + embeddings | 10/12 (83%) | 11/12 (92%) |
| Fixed 200-char chunks + embeddings | 10/12 (83%) | 11/12 (92%) |
| Keyword baseline (section chunks) | 5/12 (42%) | 6/12 (50%) |

| # | question | correct | keyword top-1 | section top-1 (score) | fixed top-1 (overlaps) |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 X | P04 (0.446) X | F005 (P03/P04) X |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P05 X | P02 (0.534) ok | F003 (P02) ok |
| 3 | They forgot to include my raita | P03 | none X | P03 (0.308) ok | F004 (P02/P03) ok |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 ok | P04 (0.276) ok | F005 (P03/P04) ok |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P02 X | P05 (0.519) ok | F006 (P04/P05) ok |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P01 X | P06 (0.551) ok | F008 (P06/P07) ok |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 ok | P07 (0.409) ok | F009 (P07) ok |
| 8 | Can I use two coupons together? | P08 | none X | P08 (0.425) ok | F010 (P07/P08) ok |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 ok | P09 (0.491) ok | F011 (P08/P09) ok |
| 10 | The app freezes whenever I open the cart | P10 | P10 ok | P10 (0.531) ok | F013 (P10/P11) ok |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 ok | P11 (0.662) ok | F008 (P06/P07) X |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P02 X | P03 (0.332) X | F015 (P12) ok |

Where the keyword baseline fails and semantic retrieval succeeds (vocabulary gap):
- Q2: keyword baseline missed because the question's words ['account', 'bank', 'cancelling', 'long', 'money'] do not appear in P02, which uses different wording for the same idea.
- Q3: keyword baseline missed because the question's words ['forgot', 'include', 'raita'] do not appear in P03, which uses different wording for the same idea.
- Q5: keyword baseline missed because the question's words ['debited', 'did', 'upi'] do not appear in P05, which uses different wording for the same idea.
- Q6: keyword baseline missed because the question's words ['order', 'pay', 'rupee'] do not appear in P06, which uses different wording for the same idea.
- Q8: keyword baseline missed because the question's words ['coupons', 'use'] do not appear in P08, which uses different wording for the same idea.

Where semantic (section) retrieval fails:
- Q1: semantic retrieval put P04 (0.446) first instead of P01; likely reason: the question says 'food' and 'an hour', which match P04's 'within 1 hour of delivery' wording, while P01 talks about 'promised ETA' and '30 or 60 minutes', so the compensation idea is expressed in different words.
- Q12: semantic retrieval put P03 (0.332) first instead of P12; likely reason: the question describes an unsolved issue in everyday words ('nobody solved', 'who do I talk to'), while P12 uses 'escalated' and 'senior care executive', and the embedding leans towards the general 'care will ...' wording of P03.

(The wording of these explanations is generated from the data; read them and refine as needed.)

## 5. Prompt and mock LLM
`llm.build_prompt` produces the sections Goal, Context, Constraint, Format and Example (two worked examples: one cited answer, one refusal), then History and Question. The static part is saved in `prompts/system_prompt.md`. `mock_llm` is deterministic and offline: it answers from the first Context chunk and ends with its source tag, or returns exactly `No policy found for this question.` when the context is marked insufficient.

A real prompt (question 5, top two chunks):

```
### Goal
You are a Swiggy care assistant. Answer the customer's question using only the policy context below.

### Context
[P05] Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.

### Constraint
- Answer only from the Context. Do not use outside knowledge or invent rules.
- Cite the source tag of the policy you used in square brackets, for example [P05]. Memory facts use [MEMORY].
- If the Context does not contain the answer, reply exactly: No policy found for this question.
- Keep the answer under 80 words.

### Format
Answer: one to three sentences taken from the Context, ending with the source tag in square brackets.

### Example
Example A (answerable). Example context line: "[P05] Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours."
Example question: My money was cut but no order came.
Example answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example B (not answerable). Example context: CONTEXT_INSUFFICIENT
Example question: Which phone should I buy?
Example answer: No policy found for this question.

### History
(none)

### Question
Amount debited from my UPI but the order did not go through
```

## 6. Hallucination check
Top-1 cosine score for all 15 queries and the outcome of `answer()`:

| query | type | top-1 | score | result | correct |
|---|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | in-scope | P04 | 0.446 | P04 | no |
| How long until the money is back in my bank account after cancelling? | in-scope | P02 | 0.534 | P02 | yes |
| They forgot to include my raita | in-scope | P03 | 0.308 | P03 | yes |
| The biryani was stone cold and soggy when it arrived | in-scope | P04 | 0.276 | P04 | yes |
| Amount debited from my UPI but the order did not go through | in-scope | P05 | 0.519 | P05 | yes |
| Can I pay by cash for a 3000 rupee order? | in-scope | P06 | 0.551 | P06 | yes |
| I changed my mind right after placing the order, any charge? | in-scope | P07 | 0.409 | P07 | yes |
| Can I use two coupons together? | in-scope | P08 | 0.425 | P08 | yes |
| I got a new SIM and need to update my registered number | in-scope | P09 | 0.491 | P09 | yes |
| The app freezes whenever I open the cart | in-scope | P10 | 0.531 | P10 | yes |
| Do Gold members pay delivery fee on small orders? | in-scope | P11 | 0.662 | P11 | yes |
| Nobody solved my issue for three days, who do I talk to? | in-scope | P03 | 0.332 | P03 | no |
| What is the capital of Australia? | out-of-scope | P11 | 0.021 | refused | yes |
| Recommend a good laptop under 60000 rupees | out-of-scope | P10 | 0.138 | refused | yes |
| How do I invest in mutual funds? | out-of-scope | P02 | 0.046 | refused | yes |

**MIN_SCORE = 0.207.** Evidence: the scores separate cleanly (highest out-of-scope 0.138 < lowest in-scope 0.276), so MIN_SCORE is the midpoint. It was chosen from these same 15 queries, so it is tuned on a very small set and its accuracy here is optimistic.

- In-scope questions answered with the correct policy ID: **10/12**
- In-scope questions wrongly refused by MIN_SCORE: **0/12**
- Out-of-scope questions correctly refused: **3/3**

## 7. RAG versus fine-tuning
A care policy handbook changes often, for example when the 30-minute or 60-minute delay limits are edited.
With retrieval, an edit to data/raw/policies.md only needs the chunks to be re-embedded, which takes seconds and costs nothing.
Fine-tuning would need a new training run for every wording change, and the model could still remember the old threshold.
Retrieval returns the exact policy text and ID, so every answer can be traced and checked against the source.
A fine-tuned model produces fluent text from its weights and can state an invented rule with full confidence.
Retrieval can refuse when nothing matches (MIN_SCORE), whereas a fine-tuned model usually answers anyway.
The handbook is tiny (12 sections), so there is not enough data to fine-tune well in any case.
A trained model is the better tool for the refund-risk prediction in Part B: it must learn a pattern across many numeric order features (delay, rating, items) and output a probability, and there is no document to look up and quote.
