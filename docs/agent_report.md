# Agent report (Part E)

## 1. Rule table
The agent loop is Perceive (input dictionary: raw text, order ID found by regular expression, ticket category from `classify_ticket`), Reason (validate, then pick tools by the rule table; a "Thought" string is stored in every trace entry), Act (call the tools) and Observe (tool results go into the Context of `build_prompt` and the mock LLM writes the answer). Rules are checked top to bottom and the first match decides:

| rule | condition | tools / action |
|---|---|---|
| R0 | empty or whitespace message | refuse politely, no tool |
| R1 | malformed order ID (ORD + not exactly 6 digits) and no valid one | refuse politely, no tool |
| R2 | well-formed order ID in the message (any ticket class) | `get_order_details`; if not found, refuse and call nothing else; otherwise `check_delay_compensation`; also `predict_refund_risk` when the class is refund_status or the text says "risk" |
| R3 | asks what it asked earlier ("what did I ask", "earlier") | vector-memory recall of the most similar earlier user turn, no tool |
| R4 | asks for its name or order ("remind me", "my name", "which order") | answer from the key-facts dictionary, no tool |
| R5 | late/delay/compensation/credit/wait words and a remembered order ID | same tools as R2, using the remembered ID |
| R6 | greeting | no tool |
| R7 | anything else (policy question or complaint) | `search_policy`; answer only if the top score reaches MIN_SCORE, else "No policy found for this question." |

The ticket class only matters for adding the risk check; a well-formed ID always triggers the order tools. Each prompt contains the key facts, the buffer view (at most 150 whitespace-separated words) and the recalled turns.

## 2. Validation behaviour

| case | message | tools called | answer |
|---|---|---|---|
| malformed ID | 'Where is ORD00026?' | none | Sorry, that order ID does not look right. Order IDs look like ORD000123 (ORD followed by exactly six digits). Please check it and send it again. |
| empty message | '   ' | none | Sorry, I did not get a message. Please tell me what you need help with. |
| unknown ID | 'ORD999999 never reached me' | get_order_details | Sorry, I could not find order ORD999999. Please check the order ID and try again. |

## 3. Scripted 12-turn session
Buffer tokens = whitespace-separated words in the buffer view used for that turn's prompt (limit 150). "Dropped" = some older turns are hidden from that view but remain in the buffer, vector memory and key facts.

| turn | user | answer | route | tools called | buffer tokens | older turns dropped | recalled (turn: score) |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav! I can help with late orders, refunds, payments and care policies. What do you need? [MEMORY] | R6 greeting | none | 6 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01] | R2 order id in message | get_order_details, check_delay_compensation | 30 | no | 1: 0.152 |
| 3 | Will I get any compensation for it? | Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01] | R5 remembered order id | get_order_details, check_delay_compensation | 55 | no | 2: 0.113, 1: 0.045 |
| 4 | Also what is the refund timeline for UPI? | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | R7 policy search | search_policy | 81 | no | 2: 0.271, 3: 0.218 |
| 5 | Can I use two promo codes next time? | Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | R7 policy search | search_policy | 136 | no | 2: 0.240, 3: 0.153 |
| 6 | How do I change my registered mobile number? | Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | R7 policy search | search_policy | 145 | yes | 5: 0.220, 2: 0.135 |
| 7 | Do Gold members get free delivery? | Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | R7 policy search | search_policy | 147 | yes | 2: 0.192, 3: 0.188 |
| 8 | The app freezes on the cart page. | App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | R7 policy search | search_policy | 134 | yes | 2: 0.188, 7: 0.130 |
| 9 | What is the cancellation fee after the restaurant accepts? | Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | R7 policy search | search_policy | 140 | yes | 4: 0.324, 7: 0.307 |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | R7 policy search | search_policy | 148 | yes | 7: 0.420, 9: 0.230 |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav, and the order you complained about is ORD000266. [MEMORY] | R4 key facts | none | 147 | yes | 2: 0.492, 3: 0.188 |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" [MEMORY] | R3 vector recall | none | 133 | yes | 6: 0.555, 11: 0.306 |

Final key facts: `{'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}`

Which memory component supplied what:
- Turn 3 (no order ID in the message): the **key facts** supplied the remembered order ID ORD000266 (rule R5); the tools then gave delay 104 and INR 100.
- Turn 11: the **key facts** supplied the name and the order, because the buffer view had already dropped the early turns.
- Turn 12: the **vector memory** recalled turn 6 with cosine similarity 0.555.

Checks:
- PASS: Turn 3 states delay 104 and INR 100 for ORD000266 (no order ID in the message)
- PASS: Turn 11 names ORD000266 and Aarav, after older turns were dropped from the buffer view
- PASS: Turn 12 names turn 6 and the registered mobile number question
- PASS: Buffer view never exceeds 150 tokens

## 4. Scenario evaluation (fresh session each)

| # | message | tools called | delay_min | compensation_inr | expected | match |
|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation | 104 | 100 | delay 104, INR 100, policy P01 | PASS |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation | 58 | 50 | delay 58, INR 50, policy P01 | PASS |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation | 30 | 50 | delay 30, INR 50, policy P01 | PASS |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation | 29 | 0 | delay 29, INR 0 | PASS |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | delay 8, INR 0 | PASS |
| 6 | ORD999999 never reached me | get_order_details | - | - | order not found: only get_order_details called, then a polite refusal | PASS |
| 7 | Where is ORD00026? | none | - | - | malformed ID rejected, no tool called at all | PASS |
| 8 | How long does a card refund take? | search_policy | - | - | no order ID, search_policy used, policy P02 cited | PASS |

## 5. Single agent or several
I built one agent because every request here is a short, single-turn decision: classify, pick one or two tools, answer. A single loop with a rule table is easy to test against the eight scenarios, and its memory is in one place, so nothing can get out of sync.
Splitting would add hand-offs (and chances to lose the order ID or the delay) without making any answer better.
I would split it into several agents when the work grows in different directions that need different tools, permissions or reviewers.
For example: a Triage agent (owns classification and validation, hands on the ticket class, order ID and customer facts), an Order-and-Refund agent (owns order lookup, compensation and the risk model, hands on the delay, INR amount and risk flag), a Policy agent (owns retrieval and cited answers, hands on the policy ID and text) and a Supervisor that merges their outputs.
That split would also let a human review only the refund-risk agent's high-risk decisions, and let each agent be scaled, tested and versioned on its own.
