"""Part E checks. A deterministic fake embedder replaces MiniLM and classify_ticket is stubbed, so these run fast and offline."""
import hashlib
import re

import numpy as np
import pytest

import agent
import memory
import text as T
import tools


def _fake_embed(texts):
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", t.lower()):
            out[i, int(hashlib.md5(T._stemmer.stem(w).encode()).hexdigest(), 16) % 384] += 1
        out[i] /= (np.linalg.norm(out[i]) or 1)
    return out


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(T, "embed_texts", _fake_embed)
    monkeypatch.setattr(T, "classify_ticket", lambda t: ("late_delivery", 0.9))


# ------------------------------------------------------------------ tools
@pytest.mark.parametrize("oid,delay,inr", [("ORD000266", 104, 100), ("ORD000047", 58, 50), ("ORD000009", 30, 50),
                                           ("ORD000001", 29, 0), ("ORD000002", 8, 0)])
def test_delay_compensation_boundaries(oid, delay, inr):
    r = tools.check_delay_compensation(oid)
    assert (r["delay_min"], r["compensation_inr"], r["policy_id"]) == (delay, inr, "P01")


def test_order_details_keys_and_errors():
    d = tools.get_order_details("ORD000266")
    assert {"order_id", "city", "payment_mode", "promised_eta_min", "actual_delivery_min", "delay_min",
            "order_value_inr", "membership_level"} <= set(d)
    assert (d["promised_eta_min"], d["actual_delivery_min"]) == (30, 134)
    assert "error" in tools.get_order_details("ORD00026")
    assert "error" in tools.get_order_details("ORD999999")
    assert "error" in tools.check_delay_compensation("bad")


def test_predict_refund_risk_returns_probability_and_flag():
    r = tools.predict_refund_risk("ORD000266")
    assert 0 <= r["risk_probability"] <= 1 and isinstance(r["high_risk"], bool)


# ------------------------------------------------------------------ memory
def test_facts_use_get_with_default_and_update():
    m = memory.Memory()
    assert m.get_fact("name", "unknown") == "unknown"
    m.add_user("Hi, I am Aarav from Pune.")
    m.add_user("My order ORD000266 was late")
    assert (m.get_fact("name"), m.get_fact("city"), m.get_fact("last_order_id")) == ("Aarav", "Pune", "ORD000266")


def test_buffer_view_respects_token_limit_but_keeps_everything():
    m = memory.Memory()
    for i in range(10):
        m.add_user("word " * 40)
        m.add_ai("reply " * 40)
    assert m.view_tokens() <= memory.MAX_CONTEXT_TOKENS
    assert len(m.history_for_prompt()) < len(m.buffer) == 20
    assert len(m._vectors) == 10


def test_recall_finds_similar_turn():
    m = memory.Memory()
    m.add_user("How do I change my registered mobile number?")
    m.add_user("Do Gold members get free delivery?")
    assert m.recall("What did I ask about changing my number?", k=1)[0]["turn"] == 1


# ------------------------------------------------------------------ agent
def test_validation_cases_call_no_extra_tools():
    for msg, expected in [("Where is ORD00026?", []), ("   ", []), ("ORD999999 never reached me", ["get_order_details"])]:
        r = agent.run_agent(msg, memory.Memory())
        assert r["tools_called"] == expected and "Sorry" in r["answer"]


def test_trace_entries_have_required_keys():
    r = agent.run_agent("ORD000266 was delivered so late", memory.Memory())
    assert r["trace"] and all({"thought", "action", "action_input", "observation"} <= set(t) for t in r["trace"])
    assert "104" in r["answer"] and "100" in r["answer"] and r["answer"].endswith("[P01]")


def test_remembered_order_used_when_message_has_no_id():
    m = memory.Memory()
    agent.run_agent("My order ORD000266 was very late.", m)
    r = agent.run_agent("Will I get any compensation for it?", m)
    assert r["tools_called"][:2] == ["get_order_details", "check_delay_compensation"]
    assert "104" in r["answer"] and "ORD000266" in r["answer"]


def test_memory_questions_use_facts_then_recall():
    m = memory.Memory()
    agent.run_agent("Hi, I am Aarav from Pune.", m)
    agent.run_agent("My order ORD000266 was very late.", m)
    agent.run_agent("How do I change my registered mobile number?", m)
    r = agent.run_agent("Remind me which order I complained about and what is my name?", m)
    assert r["answer"].startswith("Your name is Aarav") and "ORD000266" in r["answer"] and r["tools_called"] == []
    r = agent.run_agent("What did I ask earlier about changing my number?", m)
    assert "turn 3" in r["answer"] and r["tools_called"] == []


def test_policy_question_uses_search_policy_only():
    r = agent.run_agent("How long does a card refund take?", memory.Memory())
    assert r["tools_called"] == ["search_policy"]
