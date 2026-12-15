"""Part E: care agent. run_agent(message, session) -> {"answer", "trace", "tools_called", "perception", "memory", "route"}.

Rule table (checked top to bottom; the first rule that matches decides the route):
  R0  empty / whitespace message                      -> refuse, no tool
  R1  malformed order ID (ORD + not 6 digits), no valid one -> refuse, no tool
  R2  well-formed order ID in the message             -> get_order_details; if not found: refuse (nothing else is called);
                                                        else check_delay_compensation (any class); predict_refund_risk
                                                        also when the ticket category is refund_status or the text says "risk"
  R3  asks what it asked earlier ("what did I ask", "earlier") -> vector-memory recall, no tool
  R4  asks for its name / order ("remind me", "my name", "which order") -> key facts, no tool
  R5  late/delay/compensation/credit/wait words and a remembered order ID -> same tools as R2 using the remembered ID
  R6  greeting                                         -> no tool
  R7  anything else (policy question or complaint)     -> search_policy
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402
import text as T  # noqa: E402
import tools  # noqa: E402
from memory import Memory  # noqa: E402

TOOLS = {"get_order_details": tools.get_order_details, "check_delay_compensation": tools.check_delay_compensation,
         "predict_refund_risk": tools.predict_refund_risk, "search_policy": tools.search_policy}
_CANDIDATE = re.compile(r"\bORD\d+\b", re.I)
_VALID = re.compile(r"ORD\d{6}")
_GREETING = re.compile(r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening))\b", re.I)
_LATE = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*)\b", re.I)
_RECALL_Q = re.compile(r"\b(what did i ask|did i ask|i asked|earlier)\b", re.I)
_FACT_Q = re.compile(r"\b(my name|which order|what order|remind me)\b", re.I)

REFUSE_EMPTY = "Sorry, I did not get a message. Please tell me what you need help with."
REFUSE_MALFORMED = ("Sorry, that order ID does not look right. Order IDs look like ORD000123 "
                    "(ORD followed by exactly six digits). Please check it and send it again.")
REFUSE_NOT_FOUND = "Sorry, I could not find order {oid}. Please check the order ID and try again."


def new_session():
    return Memory()


def _facts_line(mem):
    return "KEY FACTS: " + "; ".join(f"{k}={mem.get_fact(k, 'unknown')}" for k in ("name", "city", "last_order_id"))


def run_agent(message, session):
    """Perceive -> Reason -> Act -> Observe. `session` is a Memory (or a dict holding one under 'memory')."""
    mem = session.setdefault("memory", Memory()) if isinstance(session, dict) else session
    trace, called = [], []

    def step(thought, action, action_input, observation):
        trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})

    def call(name, thought, **kwargs):
        obs = TOOLS[name](**kwargs)
        called.append(name)
        step(thought, name, kwargs, obs)
        return obs

    def finish(answer, route, perception=None, recalled=None):
        view = mem.history_for_prompt()
        info = {"buffer_tokens": mem.view_tokens(), "dropped": len(view) < len(mem.buffer),
                "buffer_turns_total": len(mem.buffer), "recalled": recalled or []}
        if mem.buffer and mem.buffer[-1]["role"] == "user":
            mem.add_ai(answer)
        return {"answer": answer, "trace": trace, "tools_called": called, "perception": perception or {},
                "memory": info, "route": route}

    text = message if isinstance(message, str) else ""
    # ---- Perceive
    if not text.strip():
        step("R0: the message is empty, so there is nothing to act on and no tool is needed.", "refuse", {}, REFUSE_EMPTY)
        return finish(REFUSE_EMPTY, "R0 empty")
    category, conf = T.classify_ticket(text)
    cands = [c.upper() for c in _CANDIDATE.findall(text)]
    valid = [c for c in cands if _VALID.fullmatch(c)]
    bad = [c for c in cands if not _VALID.fullmatch(c)]
    perception = {"text": text, "order_id": valid[0] if valid else None, "malformed_ids": bad,
                  "category": category, "confidence": round(conf, 3)}
    recalled = mem.recall(text, k=2)            # before this turn is stored, so it cannot match itself
    mem.add_user(text)

    # ---- Reason (rule table)
    if bad and not valid:
        step(f"R1: order ID {bad[0]} is malformed, so I will not call any tool.", "refuse", {"order_id": bad[0]}, REFUSE_MALFORMED)
        return finish(REFUSE_MALFORMED, "R1 malformed id", perception, recalled)

    remembered = mem.get_fact("last_order_id")
    order_id, route = None, None
    if valid:
        order_id, route = valid[0], "R2 order id in message"
    elif _RECALL_Q.search(text):
        route = "R3 vector recall"
    elif _FACT_Q.search(text):
        route = "R4 key facts"
    elif remembered and _LATE.search(text):
        order_id, route = remembered, "R5 remembered order id"
    elif _GREETING.search(text):
        route = "R6 greeting"
    else:
        route = "R7 policy search"

    chunks = []
    # ---- Act + Observe
    if order_id:
        details = call("get_order_details", f"{route}: look up order {order_id} first.", order_id=order_id)
        if "error" in details:
            msg = REFUSE_NOT_FOUND.format(oid=order_id)
            step("The order lookup failed, so I stop here and refuse politely without calling other tools.", "refuse",
                 {"order_id": order_id}, msg)
            return finish(msg, route + " (not found)", perception, recalled)
        comp = call("check_delay_compensation", "Apply policy P01 to the delay of this order.", order_id=order_id)
        amount = comp["compensation_inr"]
        verdict = f"Compensation under policy P01: INR {amount}." if amount else \
            "Under policy P01 this delay earns no compensation (INR 0)."
        chunks.append({"source": "P01", "text": f"Order {order_id} was delayed by {comp['delay_min']} minutes "
                       f"(promised {details['promised_eta_min']}, actual {details['actual_delivery_min']}). {verdict}"})
        chunks.append({"source": "ORDER", "text": f"Order {order_id}: {details['city']}, {details['payment_mode']}, "
                       f"INR {details['order_value_inr']}, {details['membership_level']} member."})
        if category == "refund_status" or re.search(r"\brisk\b", text, re.I):
            risk = call("predict_refund_risk", "The customer asks about refunds, so check the refund risk too.", order_id=order_id)
            if "error" not in risk:
                chunks.append({"source": "RISK", "text": f"Refund risk for {order_id}: {risk['risk_probability']} "
                               f"({'high' if risk['high_risk'] else 'not high'} at threshold {risk['threshold']})."})
    elif route == "R3 vector recall":
        if recalled:
            r = recalled[0]
            step(f"R3: recall the most similar earlier user turn: turn {r['turn']} (similarity {r['score']:.3f}).",
                 "memory.recall", {"query": text, "k": 2}, recalled)
            chunks.append({"source": "MEMORY", "text": f'Earlier, in turn {r["turn"]}, you asked: "{r["text"]}"'})
        else:
            step("R3: vector memory is empty.", "memory.recall", {"query": text, "k": 2}, [])
            chunks.append({"source": "MEMORY", "text": "I do not have an earlier question from you in this conversation."})
    elif route == "R4 key facts":
        name, oid = mem.get_fact("name"), mem.get_fact("last_order_id")
        step("R4: answer from the key-facts dictionary, not from the (possibly truncated) buffer.", "memory.key_facts",
             {}, dict(mem.facts))
        chunks.append({"source": "MEMORY", "text": (f"Your name is {name}" if name else "I do not know your name yet") +
                       (f", and the order you complained about is {oid}." if oid else ", and you have not mentioned an order yet.")})
    elif route == "R6 greeting":
        name = mem.get_fact("name")
        step("R6: a greeting needs no tool.", "greet", {}, name)
        chunks.append({"source": "MEMORY", "text": f"Hello{' ' + name if name else ''}! I can help with late orders, refunds, "
                       "payments and care policies. What do you need?"})
    else:
        res = call("search_policy", f"{route}: look for the policy that answers this message.", query=text)
        hits = res.get("results", [])
        if hits and hits[0]["score"] >= llm.MIN_SCORE:
            chunks = [{"source": h["chunk_id"], "text": h["text"]} for h in hits]

    history = [_facts_line(mem)]
    history += [f"RECALLED turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}" for r in recalled]
    history += [f"{t['role']}: {t['text']}" for t in mem.history_for_prompt()]
    answer = llm.mock_llm(llm.build_prompt(text, chunks, history))
    step("Observe: pass the tool results to the mock LLM through build_prompt and return its answer.", "final_answer",
         {"context_sources": [c["source"] for c in chunks]}, answer)
    return finish(answer, route, perception, recalled)
