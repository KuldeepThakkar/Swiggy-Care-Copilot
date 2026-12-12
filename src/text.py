"""Part C: ticket text cleaning, manual TF-IDF and the routing classifier used by Parts E and F.

clean_text(s)      -> list of lower-case word tokens (no URL, mention, hashtag, order reference, punctuation, digit)
clean_string(s)    -> the same tokens joined by single spaces (used for sentence embeddings)
preprocess(s)      -> string: clean tokens without stop words, Porter-stemmed (used for Bag-of-Words / TF-IDF)
classify_ticket(t) -> (category, confidence) with the classifier named in CHOSEN_CLASSIFIER
CHOSEN_CLASSIFIER is rewritten by `python src/train_text.py` (the better test macro-F1)."""
import functools
import math
import os
import re

import joblib
import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHOSEN_CLASSIFIER = "tfidf"
TFIDF_PATH = os.path.join(ROOT, "models", "ticket_tfidf_v1.pkl")
MLP_PATH = os.path.join(ROOT, "models", "ticket_mlp_v1.pt")
EMBED_MODEL = "all-MiniLM-L6-v2"

# Keep negations: "has not arrived" must differ from "has arrived".
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - {"not", "no", "never", "nor"}
_stemmer = PorterStemmer()

_ORDER_REF = re.compile(r"\border\s*#?\s*ord\d+\b|\bord\d+\b")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")


def clean_text(s):
    """Lowercase; remove order references, URLs, mentions, hashtags; drop punctuation and digits; tokenise."""
    s = str(s).lower()
    s = _ORDER_REF.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)           # punctuation and digits
    return s.split()


def clean_string(s):
    """Cleaned tokens joined by spaces (light cleaning, no stop-word removal, no stemming)."""
    return " ".join(clean_text(s))


def preprocess_tokens(s):
    """Cleaned tokens without stop words and one-letter tokens, Porter-stemmed."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in STOP_WORDS and len(t) > 1]


def preprocess(s):
    """preprocess_tokens joined into one string (input for CountVectorizer / TfidfVectorizer)."""
    return " ".join(preprocess_tokens(s))


def tfidf_manual(corpus, doc_index, term):
    """tf = count(term in doc) / terms in doc; idf = ln(N / docs containing term); returns tf * idf.
    corpus: list of documents, each a string (split on spaces) or a list of tokens."""
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ------------------------------------------------------------------ embeddings
@functools.lru_cache(maxsize=None)
def get_embedder():
    """Load all-MiniLM-L6-v2 once (downloaded from the public Hugging Face hub on first use, then cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed_texts(texts):
    """Encode a list of strings into an (n, 384) float32 matrix."""
    emb = np.asarray(get_embedder().encode(list(texts), show_progress_bar=False, convert_to_numpy=True),
                     dtype=np.float32)
    assert emb.ndim == 2 and emb.shape[1] == 384, emb.shape
    return emb


def build_mlp(in_dim=384, hidden=128, n_classes=6, dropout=0.3):
    """Small feed-forward network: Linear -> ReLU -> Dropout -> Linear (raw logits out)."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


# ------------------------------------------------------------------ routing
@functools.lru_cache(maxsize=None)
def _tfidf_pipeline():
    return joblib.load(TFIDF_PATH)


@functools.lru_cache(maxsize=None)
def _mlp():
    import torch
    blob = torch.load(MLP_PATH, map_location="cpu", weights_only=True)
    net = build_mlp(n_classes=len(blob["classes"]))
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net, blob["classes"]


def classify_ticket(text):
    """Return (category, confidence) for a ticket text using the chosen classifier."""
    if not str(text).strip():
        return "unknown", 0.0
    if CHOSEN_CLASSIFIER == "mlp":
        import torch
        net, classes = _mlp()
        with torch.no_grad():
            proba = torch.softmax(net(torch.tensor(embed_texts([clean_string(text)]))), dim=1)[0].numpy()
    else:
        pipe = _tfidf_pipeline()
        proba = pipe.predict_proba([preprocess(text)])[0]
        classes = list(pipe.classes_)
    i = int(np.argmax(proba))
    return str(classes[i]), float(proba[i])
