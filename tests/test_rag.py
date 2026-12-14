"""Part D checks. Chunker/prompt/mock tests need no model; retrieval tests need sentence-transformers and the store."""
import os

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

import llm
import rag


@pytest.fixture(scope="module")
def text():
    return rag.read_policies()


def test_section_chunker_returns_12_with_ids(text):
    ch = rag.section_chunker(text)
    assert [c["chunk_id"] for c in ch] == [f"P{i:02d}" for i in range(1, 13)]
    assert all(c["text"].startswith("## P") for c in ch)


def test_fixed_chunker_covers_text_exactly(text):
    ch = rag.fixed_chunker(text, 200)
    assert "".join(c["text"] for c in ch) == text
    assert all(len(c["text"]) <= 200 for c in ch)


def test_cosine_sim_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(25):
        a, b = rng.normal(size=384), rng.normal(size=384)
        assert abs(rag.cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) < 1e-6


def test_keyword_baseline_drops_zero_scores(text):
    ch = rag.section_chunker(text)
    assert rag.keyword_retrieve("zzzz qqqq", ch) == []
    top = rag.keyword_retrieve("app freezes blank screen crash cache", ch)
    assert top[0]["chunk_id"] == "P10"


def test_build_prompt_has_all_sections_and_examples():
    p = llm.build_prompt("q?", [{"source": "P05", "text": "## P05 - Failed Payments\nMoney is reversed in 48 hours."}], [])
    for h in ("### Goal", "### Context", "### Constraint", "### Format", "### Example"):
        assert h in p
    assert "[P05] Failed Payments: Money is reversed in 48 hours." in p
    assert p.count("Example answer:") == 2


def test_mock_llm_is_deterministic_and_cites_first_chunk():
    chunks = [{"source": "P05", "text": "## P05 - Failed Payments\nMoney is reversed in 48 hours."},
              {"source": "P01", "text": "## P01 - Late\nOther text."}]
    p = llm.build_prompt("q", chunks, [])
    assert llm.mock_llm(p) == llm.mock_llm(p)
    assert llm.mock_llm(p).endswith("[P05]")
    mem = llm.build_prompt("q", [{"source": "MEMORY", "text": "name: Aarav"}], [])
    assert llm.mock_llm(mem) == "name: Aarav [MEMORY]"


def test_mock_llm_refuses_when_context_insufficient():
    assert llm.mock_llm(llm.build_prompt("q", [], [])) == "No policy found for this question."


def test_answer_refuses_out_of_scope_and_cites_in_scope():
    pytest.importorskip("sentence_transformers")
    if not os.path.exists(rag.STORE_PATH):
        pytest.skip("policy store not built (run src/run_part_d.py)")
    for q in rag.OUT_OF_SCOPE:
        assert llm.answer(q) == llm.NO_ANSWER
    a = llm.answer("The app freezes whenever I open the cart")
    assert a.endswith("[P10]") and len(a.split()) < 80
