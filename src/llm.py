"""Part D: prompt builder, deterministic mock LLM and answer(). No network, no API key."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag  # noqa: E402

NO_ANSWER = "No policy found for this question."
INSUFFICIENT = "CONTEXT_INSUFFICIENT: no policy in the handbook matched this question."
MIN_SCORE = 0.207          # rewritten by `python src/run_part_d.py` from the evidence in docs/rag_report.md
MAX_ANSWER_WORDS = 60

PROMPT_HEAD = """### Goal
You are a Swiggy care assistant. Answer the customer's question using only the policy context below.

### Context
"""

PROMPT_TAIL = """### Constraint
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
"""


def _flat(text):
    """One line per chunk: '## P05 - Title\\nbody' -> 'Title: body'."""
    text = re.sub(r"^## P\d{2} - (.+)$", r"\1:", text.strip(), count=1, flags=re.M)
    return " ".join(text.split())


def write_system_prompt(path="prompts/system_prompt.md"):
    """Save the static part of the prompt (the dynamic Context and Question are filled by build_prompt)."""
    body = PROMPT_HEAD + "<retrieved chunks, one per line, each prefixed [SOURCE_TAG]>\n\n" + PROMPT_TAIL + \
        "\n### History\n<recent turns>\n\n### Question\n<customer question>\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# System prompt (static part)\n\n" + body)


def build_prompt(query, chunks, history):
    """Prompt with Goal, Context, Constraint, Format, Example (+ History and Question).
    chunks: dicts with 'source' (or 'chunk_id') and 'text'; an empty list marks the context as insufficient."""
    lines = [f"[{c.get('source') or c['chunk_id']}] {_flat(c['text'])}" for c in chunks]
    context = "\n".join(lines) if lines else INSUFFICIENT
    hist = "\n".join(f"{h['role']}: {h['text']}" if isinstance(h, dict) else str(h) for h in (history or [])) or "(none)"
    return f"{PROMPT_HEAD}{context}\n\n{PROMPT_TAIL}\n### History\n{hist}\n\n### Question\n{query}\n"


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: answers from the first Context chunk only, ending with its source tag."""
    m = re.search(r"### Context\n(.*?)\n\n### Constraint", prompt, re.S)
    context = m.group(1).strip() if m else ""
    if not context or context.startswith("CONTEXT_INSUFFICIENT"):
        return NO_ANSWER
    first = context.splitlines()[0]
    mm = re.match(r"\[([A-Za-z0-9_]+)\] (.*)", first)
    if not mm:
        return NO_ANSWER
    tag, text = mm.group(1), mm.group(2)
    sentences, words, kept = re.split(r"(?<=[.!?])\s+", text), 0, []
    for s in sentences:
        n = len(s.split())
        if kept and words + n > MAX_ANSWER_WORDS:
            break
        kept.append(s)
        words += n
    return f"{' '.join(kept)} [{tag}]"


def answer_with_details(query, history=None):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt, call mock_llm."""
    hits = rag.retrieve(query, k=3)
    top = hits[0]
    chunks = [{"source": h["chunk_id"], "text": h["text"]} for h in hits] if top["score"] >= MIN_SCORE else []
    return {"answer": mock_llm(build_prompt(query, chunks, history or [])),
            "top_id": top["chunk_id"], "top_score": top["score"], "sufficient": bool(chunks)}


def answer(query):
    """Answer a care-policy question, or refuse when retrieval is not confident enough."""
    return answer_with_details(query)["answer"]
