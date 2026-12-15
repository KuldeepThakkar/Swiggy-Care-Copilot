"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag  # noqa: E402
import text as T  # noqa: E402

MAX_CONTEXT_TOKENS = 150      # tokens approximated as whitespace-separated words

_NAME = re.compile(r"(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+([A-Z][a-z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_ORDER = re.compile(r"\bORD\d{6}\b")


def _tokens(text):
    return len(text.split())


class Memory:
    def __init__(self):
        self.buffer = []        # every turn: {"role": "user" | "AI", "text": ...}
        self.facts = {}         # name, city, last_order_id
        self._vectors = []      # one entry per user turn: {"turn", "text", "vector"}
        self._turn = 0

    # ------------------------------------------------------------ writing
    def add_user(self, text):
        """Store a user turn in the buffer, update key facts and embed it into vector memory."""
        self._turn += 1
        self.buffer.append({"role": "user", "text": text})
        self._update_facts(text)
        self._vectors.append({"turn": self._turn, "text": text, "vector": T.embed_texts([text])[0]})

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def _update_facts(self, text):
        m = _NAME.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1]

    # ------------------------------------------------------------ reading
    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """Most recent turns that fit within max_tokens (oldest first). Older turns are only hidden from this
        view; they stay in the buffer, the vector memory and the key facts."""
        view, used = [], 0
        for turn in reversed(self.buffer):
            n = _tokens(turn["text"])
            if used + n > max_tokens:
                break
            view.append(turn)
            used += n
        return list(reversed(view))

    def view_tokens(self, max_tokens=MAX_CONTEXT_TOKENS):
        return sum(_tokens(t["text"]) for t in self.history_for_prompt(max_tokens))

    def recall(self, query, k=2):
        """The k most similar past user turns by cosine similarity: [{"turn", "text", "score"}]."""
        if not self._vectors or not str(query).strip():
            return []
        q = T.embed_texts([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": rag.cosine_sim(q, v["vector"])} for v in self._vectors]
        return sorted(scored, key=lambda r: -r["score"])[:k]
