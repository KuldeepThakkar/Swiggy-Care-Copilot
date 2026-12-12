"""Part C: text report, Bag-of-Words/TF-IDF, TF-IDF + LR classifier, MiniLM + PyTorch network, comparison.
Run from repo root:  python src/train_text.py
Writes docs/text_report.md, models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt and sets CHOSEN_CLASSIFIER in src/text.py."""
import collections
import math
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
import simplemma
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text as T  # noqa: E402
from data import read_tickets, to_md  # noqa: E402

SEED = 42
EPOCHS, LR, WEIGHT_DECAY, DROPOUT, BATCH = 150, 0.003, 1e-4, 0.3, 64
EMB_CACHE = "data/processed/ticket_embeddings.npy"


def per_class(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return pd.DataFrame({"class": classes, "precision": p.round(3), "recall": r.round(3), "f1": f.round(3), "support": s})


def conf_md(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return to_md(pd.DataFrame(cm, index=pd.Index([f"true {c}" for c in classes], name="true \\ predicted"),
                              columns=[f"pred {c}" for c in classes]))


def likely_cause(text, true, pred):
    if ", also " in text.lower():
        return f"second distracting complaint ('also ...') pulls the text towards {pred}"
    return f"vocabulary overlap / ambiguity: generic wording shared between {true} and {pred}"


def main():
    tk = read_tickets("data/raw/tickets.csv")
    out = ["# Text report (Part C)\n"]

    # --------------------------------------------------------- 1 cleaning
    picks = []
    for pat in [r"https?://", r"#\w+", r"order #ORD", r"[A-Z]{12}", r"@\w+"]:
        m = tk[tk["ticket_text"].str.contains(pat, regex=True)]
        if len(m):
            picks.append(m.index[0])
    picks = list(dict.fromkeys(picks))
    picks += [i for i in tk.index if i not in picks][: max(0, 5 - len(picks))]   # fill up to five examples
    picks = picks[:5]
    ex = pd.DataFrame({"original": tk.loc[picks, "ticket_text"].values,
                       "clean_text": [" ".join(T.clean_text(t)) for t in tk.loc[picks, "ticket_text"]],
                       "preprocess": [T.preprocess(t) for t in tk.loc[picks, "ticket_text"]]})
    bad = re.compile(r"https?|www|@|#|\d|[^\w\s]|ord\d|_")
    assert all(not bad.search(" ".join(T.clean_text(t))) for t in tk["ticket_text"])
    toks = collections.Counter(w for t in tk["ticket_text"] for w in T.clean_text(t)
                               if w not in T.STOP_WORDS and len(w) > 1)
    diff = [(w, c, T._stemmer.stem(w), simplemma.lemmatize(w, lang="en")) for w, c in toks.most_common()
            if T._stemmer.stem(w) != simplemma.lemmatize(w, lang="en")][:3]
    dtab = pd.DataFrame(diff, columns=["word", "count", "stem (chosen)", "lemma (not chosen)"])
    out.append(f"""## 1. Text cleaning
`clean_text` returns a list of tokens; `preprocess` returns a string of stemmed non-stop-word tokens. Checked on all {len(tk)} tickets: no web address, mention, hashtag, order reference, punctuation or digit remains.
Stop words: scikit-learn's English list minus the negations not/no/never/nor (a ticket that says an order has *not* arrived must keep that word).

{to_md(ex, index=False)}

Words where stemming and lemmatization differ (lemmas from simplemma, used here only for this comparison):

{to_md(dtab, index=False)}

**Chosen: stemming (Porter).** For routing we only need words of the same family (deliver, delivered, delivery) to land on the same feature, and a stem does that with no dictionary and no extra download. Stems need not be real words, which does not matter because nobody reads the features; a lemmatizer can leave related forms apart and is slower.
""")

    # --------------------------------------------------------- 2 BoW / TF-IDF
    pre = [T.preprocess(t) for t in tk["ticket_text"]]
    cv, tv = CountVectorizer(), TfidfVectorizer()
    bow, tfm = cv.fit_transform(pre), tv.fit_transform(pre)
    zero = lambda m: 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))  # noqa: E731
    mat = pd.DataFrame({"matrix": ["Bag of Words", "TF-IDF"], "shape": [str(bow.shape), str(tfm.shape)],
                        "zero_cells_pct": [round(zero(bow), 2), round(zero(tfm), 2)]})
    docs = [p.split() for p in pre]
    di = next(i for i, d in enumerate(docs) if "refund" in d)
    term = "refund"
    d = docs[di]
    cnt, n_terms = d.count(term), len(d)
    n_docs, df_ = len(docs), sum(1 for x in docs if term in x)
    tf_, idf_ = cnt / n_terms, math.log(n_docs / df_)
    man = T.tfidf_manual(docs, di, term)
    top5 = sorted(((w, T.tfidf_manual(docs, di, w)) for w in set(d)), key=lambda x: -x[1])[:5]
    out.append(f"""## 2. Bag of Words and TF-IDF (all {len(tk)} preprocessed tickets)
Vocabulary size: **{len(cv.vocabulary_)}**

{to_md(mat, index=False)}

### tfidf_manual by hand
Ticket index {di} (id {tk.loc[di, 'ticket_id']}): "{tk.loc[di, 'ticket_text']}" -> preprocessed: `{pre[di]}`. Term: `{term}`.
- count of term in document = {cnt}; total terms in document = {n_terms}; tf = {cnt}/{n_terms} = {tf_:.4f}
- total documents N = {n_docs}; documents containing the term = {df_}; idf = ln({n_docs}/{df_}) = {idf_:.4f}
- tf-idf = {tf_:.4f} x {idf_:.4f} = **{tf_ * idf_:.4f}**; `tfidf_manual` returns **{man:.4f}**

Five highest-scoring terms of this ticket under `tfidf_manual`:

{to_md(pd.DataFrame(top5, columns=['term', 'tfidf_manual']), index=False)}
""")

    # --------------------------------------------------------- 3 balance
    bal = tk["category"].value_counts().sort_index().rename("tickets").rename_axis("category")
    out.append(f"## 3. Class balance\n\n{to_md(bal)}\n")

    # --------------------------------------------------------- 4 classifier 1
    idx = np.arange(len(tk))
    tr, te = train_test_split(idx, test_size=0.2, stratify=tk["category"], random_state=SEED)
    y_tr, y_te = tk["category"].to_numpy()[tr], tk["category"].to_numpy()[te]
    classes = sorted(tk["category"].unique())
    pre_a = np.array(pre)
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=10, max_iter=2000, random_state=SEED))])
    pipe.fit(pre_a[tr], y_tr)
    pred1 = pipe.predict(pre_a[te])
    mf1_lr = f1_score(y_te, pred1, average="macro")
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")
    out.append(f"""## 4. Classifier 1: TF-IDF + logistic regression
Split 80/20 stratified on category, random_state=42 ({len(tr)} train / {len(te)} test). The vectoriser is fitted on training tickets only (inside the pipeline). C=10 was fixed in advance, not tuned.

{to_md(per_class(y_te, pred1, classes), index=False)}

**Macro-F1: {mf1_lr:.4f}**

{conf_md(y_te, pred1, classes)}
""")

    # --------------------------------------------------------- 5 classifier 2
    pred2, mf1_mlp = None, None
    try:
        import torch
        import torch.nn as nn
        if os.path.exists(EMB_CACHE) and np.load(EMB_CACHE).shape == (len(tk), 384):
            E = np.load(EMB_CACHE)
        else:
            E = T.embed_texts([T.clean_string(t) for t in tk["ticket_text"]])
            np.save(EMB_CACHE, E)
        assert E.shape[1] == 384
        cidx = {c: i for i, c in enumerate(classes)}
        yi = np.array([cidx[c] for c in tk["category"]])
        torch.manual_seed(SEED)
        g = torch.Generator().manual_seed(SEED)
        Xtr, ytr = torch.tensor(E[tr], dtype=torch.float32), torch.tensor(yi[tr], dtype=torch.long)
        Xte = torch.tensor(E[te], dtype=torch.float32)
        net = T.build_mlp(384, 128, len(classes), DROPOUT)
        criterion = nn.CrossEntropyLoss()                     # applied to raw logits and integer labels
        optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        losses = []
        for epoch in range(1, EPOCHS + 1):
            net.train()
            perm = torch.randperm(len(Xtr), generator=g)
            total = 0.0
            for i in range(0, len(Xtr), BATCH):
                b = perm[i:i + BATCH]
                optimizer.zero_grad()                         # 1. clear gradients
                logits = net(Xtr[b])                          # 2. forward pass
                loss = criterion(logits, ytr[b])              # 3. loss
                loss.backward()                               # 4. backward pass
                optimizer.step()                              # 5. parameter update
                total += loss.item() * len(b)
            if epoch % 10 == 0:
                losses.append({"epoch": epoch, "train_loss": round(total / len(Xtr), 4)})
        net.eval()
        with torch.no_grad():
            pred2 = np.array(classes)[net(Xte).argmax(1).numpy()]
            pred2_tr = np.array(classes)[net(Xtr).argmax(1).numpy()]
        mf1_mlp = f1_score(y_te, pred2, average="macro")
        mf1_mlp_tr = f1_score(y_tr, pred2_tr, average="macro")
        torch.save({"state_dict": net.state_dict(), "classes": classes}, "models/ticket_mlp_v1.pt")
        out.append(f"""## 5. Classifier 2: MiniLM sentence embeddings + PyTorch network
Embeddings: all-MiniLM-L6-v2 on lightly cleaned text (`clean_string`, not stemmed), matrix shape {E.shape} (asserted 384 columns). Same split as classifier 1.
Network: Linear(384,128) -> ReLU -> Dropout({DROPOUT}) -> Linear(128,{len(classes)}); `nn.CrossEntropyLoss` on raw logits; Adam, learning rate {LR}; {EPOCHS} epochs, batch size {BATCH}; loop order: zero_grad, forward, loss, backward, step.
Regularization: dropout {DROPOUT} (stops the small network relying on single hidden units) and weight decay {WEIGHT_DECAY} (keeps weights small). Evaluation uses `net.eval()` and `torch.no_grad()`.

Training loss every 10 epochs:

{to_md(pd.DataFrame(losses), index=False)}

{to_md(per_class(y_te, pred2, classes), index=False)}

**Macro-F1: {mf1_mlp:.4f}** (train macro-F1 {mf1_mlp_tr:.4f})

{conf_md(y_te, pred2, classes)}

Overfitting: the training loss falls from {losses[0]['train_loss']} to {losses[-1]['train_loss']}, so the network fits the training tickets almost perfectly. Train macro-F1 {mf1_mlp_tr:.3f} against test macro-F1 {mf1_mlp:.3f} (gap {mf1_mlp_tr - mf1_mlp:.3f}) shows {"mild" if mf1_mlp_tr - mf1_mlp < 0.05 else "clear"} overfitting: {"dropout and weight decay keep it small" if mf1_mlp_tr - mf1_mlp < 0.05 else "fewer epochs or stronger regularization would help"}, but the model has still memorised some training tickets.
""")
    except ImportError as e:
        out.append(f"## 5. Classifier 2\nSKIPPED: {e}. Install torch and sentence-transformers and re-run.\n")
        print("WARNING: classifier 2 skipped:", e)

    # --------------------------------------------------------- 6 compare
    comp = pd.DataFrame({"class": classes + ["MACRO-F1"],
                         "tfidf_lr_f1": list(per_class(y_te, pred1, classes)["f1"]) + [round(mf1_lr, 4)]})
    if pred2 is not None:
        comp["mlp_f1"] = list(per_class(y_te, pred2, classes)["f1"]) + [round(mf1_mlp, 4)]
    chosen = "mlp" if (pred2 is not None and mf1_mlp > mf1_lr) else "tfidf"
    better_pred, other_pred = (pred2, pred1) if chosen == "mlp" else (pred1, pred2)
    better_name, other_name = ("MLP", "TF-IDF+LR") if chosen == "mlp" else ("TF-IDF+LR", "MLP")
    errs = []
    for name, pr in ((better_name, better_pred), (other_name, other_pred)):
        if pr is None:
            continue
        for k in np.where(pr != y_te)[0]:
            errs.append((tk.loc[te[k], "ticket_id"], name, tk.loc[te[k], "ticket_text"], y_te[k], pr[k]))
    seen, rows = set(), []
    for tid, name, txt, tru, prd in errs:
        if tid in seen and len(seen) >= 5:
            continue
        seen.add(tid)
        rows.append({"classifier": name, "ticket_id": tid, "ticket_text": txt, "true": tru, "predicted": prd,
                     "likely cause": likely_cause(txt, tru, prd)})
    etab = pd.DataFrame(rows[:12])
    out.append(f"""## 6. Comparison and error analysis
Test macro-F1 and per-class F1:

{to_md(comp, index=False)}

Wrong test predictions (the better classifier's errors first, then the other's; {len(set(etab['ticket_id']))} distinct tickets listed). The causes were assigned by a simple rule (a ', also ...' clause means a second complaint; otherwise vocabulary overlap) and should be read and edited by the author.

{to_md(etab, index=False)}

**Chosen for routing in Parts E and F: {better_name}** (higher test macro-F1). Limitation: this choice is made on the test set (one of the two allowed exceptions). {"It is also cheaper to serve: no embedding model is loaded per request." if chosen == "tfidf" else "It needs the embedding model loaded at serving time."}
""")
    s = open("src/text.py", encoding="utf-8").read()
    s = re.sub(r'(?m)^CHOSEN_CLASSIFIER = .*$', f'CHOSEN_CLASSIFIER = "{chosen}"', s)
    open("src/text.py", "w", encoding="utf-8").write(s)
    import importlib
    importlib.reload(T)
    r = T.classify_ticket("my order has not arrived and it is late")
    assert r[0] == "late_delivery", r
    out.append(f"`classify_ticket(\"my order has not arrived and it is late\")` -> {r[0]} (confidence {r[1]:.3f})\n")

    open("docs/text_report.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
