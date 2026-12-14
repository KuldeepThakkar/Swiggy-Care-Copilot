"""Part D: chunking, embeddings, cosine similarity, plain-file store, retrieval and a keyword baseline."""
import functools
import json
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text as T  # noqa: E402  (shares the MiniLM embedder with Parts C and E)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_PATH = os.path.join(ROOT, "data", "raw", "policies.md")
STORE_PATH = os.path.join(ROOT, "data", "processed", "policy_store.jsonl")
HEADER = re.compile(r"(?m)^## (P\d{2}) - (.+)$")

# 12 labelled in-scope questions and 3 out-of-scope ones (from the brief)
QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def read_policies(path=POLICY_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunker(text):
    """One chunk per policy section; keeps the policy ID, title and character span."""
    ms = list(HEADER.finditer(text))
    chunks = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        body = text[m.start():end].strip()
        chunks.append({"chunk_id": m.group(1), "title": m.group(2), "text": body,
                       "start": m.start(), "end": m.start() + len(body)})
    return chunks


def fixed_chunker(text, size=200):
    """Cut the whole handbook into consecutive chunks of `size` characters."""
    return [{"chunk_id": f"F{n:03d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for n, i in enumerate(range(0, len(text), size), start=1)]


def overlapping_policies(chunk, sections):
    """Policy IDs whose section text overlaps the chunk's character span."""
    return [s["chunk_id"] for s in sections if chunk["start"] < s["end"] and chunk["end"] > s["start"]]


def embed_chunks(chunks):
    emb = T.embed_texts([c["text"] for c in chunks])
    assert emb.shape[1] == 384
    return emb


def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(path=STORE_PATH):
    """Embed the section chunks and write one JSON line per chunk: chunk_id, text, vector."""
    chunks = section_chunker(read_policies())
    emb = embed_chunks(chunks)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, emb):
            f.write(json.dumps({"chunk_id": c["chunk_id"], "text": c["text"], "vector": [float(x) for x in v]}) + "\n")
    return path


def load_store(path=STORE_PATH):
    """Read a store file into a list of {chunk_id, text, vector(np.array)}."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run python src/run_part_d.py (or rag.build_store()) first")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["vector"] = np.asarray(r["vector"], dtype=float)
    return rows


@functools.lru_cache(maxsize=None)
def _default_store():
    return load_store()


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity: list of {chunk_id, text, score}, descending."""
    store = _default_store() if store is None else store
    q = T.embed_texts([query])[0]
    scores = [cosine_sim(q, e["vector"]) for e in store]
    order = sorted(range(len(store)), key=lambda i: (-scores[i], i))[:k]
    return [{"chunk_id": store[i]["chunk_id"], "text": store[i]["text"], "score": scores[i]} for i in order]


# ----------------------------------------------------------- keyword baseline
_STOP = set(ENGLISH_STOP_WORDS)


def _words(s):
    return re.findall(r"[a-z]+", s.lower())


def query_words(query):
    return {w for w in _words(query) if w not in _STOP}


def keyword_retrieve(query, chunks, k=3):
    """Score = number of distinct query words (stop words removed) that appear in the chunk; zero-score chunks dropped."""
    q = query_words(query)
    scores = [len(q & set(_words(c["text"]))) for c in chunks]
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:k]
    return [{"chunk_id": chunks[i]["chunk_id"], "text": chunks[i]["text"], "score": scores[i]}
            for i in order if scores[i] > 0]
