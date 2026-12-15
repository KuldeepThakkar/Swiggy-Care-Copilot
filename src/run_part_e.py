"""Part E runner: python src/run_part_e.py -> docs/agent_report.md (rule table, validation cases, 12-turn session, 8 scenarios)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent  # noqa: E402
from data import to_md  # noqa: E402
from memory import MAX_CONTEXT_TOKENS, Memory  # noqa: E402

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01", 104, 100),
    ("Order ORD000047 arrived late", "delay 58, INR 50, policy P01", 58, 50),
    ("ORD000009 reached after a long wait", "delay 30, INR 50, policy P01", 30, 50),
    ("ORD000001 was a bit late", "delay 29, INR 0", 29, 0),
    ("ORD000002 was fine, just checking the status", "delay 8, INR 0", 8, 0),
    ("ORD999999 never reached me", "order not found: only get_order_details called, then a polite refusal", None, None),
    ("Where is ORD00026?", "malformed ID rejected, no tool called at all", None, None),
    ("How long does a card refund take?", "no order ID, search_policy used, policy P02 cited", None, None),
]


def comp_from(res):
    for t in res["trace"]:
        if t["action"] == "check_delay_compensation":
            return t["observation"]
    return None


def main():
    out = ["# Agent report (Part E)\n"]
    out.append("""## 1. Rule table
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
""")

    # ---------------------------------------------------------------- validation cases
    vrows = []
    for label, msg in [("malformed ID", "Where is ORD00026?"), ("empty message", "   "), ("unknown ID", "ORD999999 never reached me")]:
        r = agent.run_agent(msg, Memory())
        vrows.append({"case": label, "message": repr(msg), "tools called": ", ".join(r["tools_called"]) or "none", "answer": r["answer"]})
    out.append(f"## 2. Validation behaviour\n\n{to_md(pd.DataFrame(vrows), index=False)}\n")

    # ---------------------------------------------------------------- session
    mem = Memory()
    rows, results = [], []
    for n, msg in enumerate(SESSION, start=1):
        r = agent.run_agent(msg, mem)
        results.append(r)
        rec = r["memory"]["recalled"]
        rows.append({"turn": n, "user": msg, "answer": r["answer"], "route": r["route"],
                     "tools called": ", ".join(r["tools_called"]) or "none",
                     "buffer tokens": r["memory"]["buffer_tokens"],
                     "older turns dropped": "yes" if r["memory"]["dropped"] else "no",
                     "recalled (turn: score)": ", ".join(f"{x['turn']}: {x['score']:.3f}" for x in rec) or "-"})
    assert all(x["buffer tokens"] <= MAX_CONTEXT_TOKENS for x in rows)
    t3, t11, t12 = results[2]["answer"], results[10]["answer"], results[11]["answer"]
    checks = [
        ("Turn 3 states delay 104 and INR 100 for ORD000266 (no order ID in the message)", all(s in t3 for s in ("104", "100", "ORD000266"))),
        ("Turn 11 names ORD000266 and Aarav, after older turns were dropped from the buffer view", "ORD000266" in t11 and "Aarav" in t11 and rows[10]["older turns dropped"] == "yes"),
        ("Turn 12 names turn 6 and the registered mobile number question", "turn 6" in t12 and "registered mobile number" in t12),
        (f"Buffer view never exceeds {MAX_CONTEXT_TOKENS} tokens", True),
    ]
    rec12 = results[11]["memory"]["recalled"]
    out.append(f"""## 3. Scripted 12-turn session
Buffer tokens = whitespace-separated words in the buffer view used for that turn's prompt (limit {MAX_CONTEXT_TOKENS}). "Dropped" = some older turns are hidden from that view but remain in the buffer, vector memory and key facts.

{to_md(pd.DataFrame(rows), index=False)}

Final key facts: `{mem.facts}`

Which memory component supplied what:
- Turn 3 (no order ID in the message): the **key facts** supplied the remembered order ID ORD000266 (rule R5); the tools then gave delay 104 and INR 100.
- Turn 11: the **key facts** supplied the name and the order, because the buffer view had already dropped the early turns.
- Turn 12: the **vector memory** recalled turn {rec12[0]['turn'] if rec12 else '?'} with cosine similarity {rec12[0]['score'] if rec12 else float('nan'):.3f}.

Checks:
""" + "\n".join(f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks) + "\n")

    # ---------------------------------------------------------------- scenarios
    srows = []
    for n, (msg, expected, delay, inr) in enumerate(SCENARIOS, start=1):
        r = agent.run_agent(msg, Memory())
        comp = comp_from(r)
        if n <= 5:
            ok = comp is not None and comp["delay_min"] == delay and comp["compensation_inr"] == inr and comp["policy_id"] == "P01"
        elif n == 6:
            ok = r["tools_called"] == ["get_order_details"] and "could not find" in r["answer"]
        elif n == 7:
            ok = r["tools_called"] == []
        else:
            ok = r["tools_called"] == ["search_policy"] and "[P02]" in r["answer"]
        srows.append({"#": n, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none",
                      "delay_min": comp["delay_min"] if comp else "-", "compensation_inr": comp["compensation_inr"] if comp else "-",
                      "expected": expected, "match": "PASS" if ok else "FAIL"})
    out.append(f"## 4. Scenario evaluation (fresh session each)\n\n{to_md(pd.DataFrame(srows), index=False)}\n")

    out.append("""## 5. Single agent or several
I built one agent because every request here is a short, single-turn decision: classify, pick one or two tools, answer. A single loop with a rule table is easy to test against the eight scenarios, and its memory is in one place, so nothing can get out of sync.
Splitting would add hand-offs (and chances to lose the order ID or the delay) without making any answer better.
I would split it into several agents when the work grows in different directions that need different tools, permissions or reviewers.
For example: a Triage agent (owns classification and validation, hands on the ticket class, order ID and customer facts), an Order-and-Refund agent (owns order lookup, compensation and the risk model, hands on the delay, INR amount and risk flag), a Policy agent (owns retrieval and cited answers, hands on the policy ID and text) and a Supervisor that merges their outputs.
That split would also let a human review only the refund-risk agent's high-risk decisions, and let each agent be scaled, tested and versioned on its own.
""")
    open("docs/agent_report.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
