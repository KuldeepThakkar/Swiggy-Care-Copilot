"""Part B tasks 2-9: split, baselines, ensembles, tuning, threshold cost, L1/L2, importance, fairness, versioning.
Run from repo root (after src/segments.py):  python src/train.py
Writes docs/modelling_report.md, models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md
and rewrites RISK_THRESHOLD in src/predict.py."""
import datetime
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import to_md  # noqa: E402

SEED = 42
FP_COST, FN_COST = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
MODEL_CSV = "data/processed/orders_model.csv"
SEGMENTS_SECTION = "data/processed/segments_section.md"
NON_FEATURES = ["order_id", "customer_id", "order_date", "refund_requested", "city", "city_tier",
                "cuisine_category", "membership_level", "payment_mode", "weather", "distance_band",
                "is_high_value_order", "segment"]


def feature_columns(df):
    """Numeric model inputs: engineered numeric columns, ordinal code, one-hot columns, one-hot segment."""
    return [c for c in df.columns if c not in NON_FEATURES]


def prepare():
    df = pd.read_csv(MODEL_CSV)
    k = df["segment"].nunique()
    for s in range(k):
        df[f"segment_{s}"] = (df["segment"] == s).astype(int)
    feats = feature_columns(df)
    X, y = df[feats], df["refund_requested"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    return df, feats, X_tr, X_te, y_tr, y_te


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def conf_table(y, proba, thr=0.5):
    tn, fp, fn, tp = confusion_matrix(y, (proba >= thr).astype(int)).ravel()
    return pd.DataFrame({"pred 0": [tn, fn], "pred 1": [fp, tp]}, index=pd.Index(["actual 0", "actual 1"], name="true class"))


def overfit_text(name, train_auc, cv_auc):
    gap = train_auc - cv_auc
    level = "strong overfitting" if gap > 0.10 else "mild overfitting" if gap > 0.03 else "no real overfitting"
    return f"{name}: train AUC {train_auc:.3f} vs CV AUC {cv_auc:.3f}, gap {gap:.3f} ({level})."


def main():
    out = [open(SEGMENTS_SECTION, encoding="utf-8").read()]
    df, feats, X_tr, X_te, y_tr, y_te = prepare()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------ 2 split
    counts = pd.DataFrame({"train": y_tr.value_counts().sort_index(), "test": y_te.value_counts().sort_index()})
    counts.index = ["0 (no refund)", "1 (refund)"]
    out.append(f"""## 2. Train/test split
80/20, stratified on refund_requested, random_state=42. Overall refund rate {100 * df['refund_requested'].mean():.3f}%.
Train rate {100 * y_tr.mean():.3f}%, test rate {100 * y_te.mean():.3f}%. Segment one-hot columns: segment_0..segment_{df['segment'].nunique() - 1}. Number of model features: {len(feats)}.

{to_md(counts.rename_axis('class'))}
""")

    # ------------------------------------------------------------------ 3 baselines
    base_acc = 1 - y_te.mean()
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    lr.fit(X_tr, y_tr)
    p_lr = lr.predict_proba(X_te)[:, 1]
    m_lr = metrics(y_te, p_lr)
    out.append(f"""## 3. Baselines and the right metric
A model that always predicts "no refund" has test accuracy **{base_acc:.4f}**. Accuracy is a poor measure here because only about {100 * y_te.mean():.1f}% of orders are refunds, so a model that never finds a refund still looks excellent while failing at the only job that matters. Precision, recall, F1 and ROC AUC look at the refund class directly.

Logistic regression (StandardScaler fitted on the training part inside a pipeline), threshold 0.5:

{to_md(conf_table(y_te, p_lr))}

precision {m_lr['precision']:.3f}, recall {m_lr['recall']:.3f}, F1 {m_lr['f1']:.3f}, ROC AUC {m_lr['roc_auc']:.3f}
""")

    # ------------------------------------------------------------------ 4 ensembles + CV
    rf0 = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1)
    xgb0 = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="logloss",
                         random_state=SEED, n_jobs=1)
    untuned = {"Logistic regression": lr, "Random forest": rf0, "XGBoost": xgb0}
    rows, over, cv_means = [], [], {}
    for name, mdl in untuned.items():
        cv = cross_val_score(mdl, X_tr, y_tr, cv=skf, scoring="roc_auc")
        mdl.fit(X_tr, y_tr)
        p = mdl.predict_proba(X_te)[:, 1]
        m = metrics(y_te, p)
        tr_auc = roc_auc_score(y_tr, mdl.predict_proba(X_tr)[:, 1])
        cv_means[name] = cv.mean()
        rows.append({"model": name, **{k: round(v, 3) for k, v in m.items()},
                     "cv_auc_mean": round(cv.mean(), 3), "cv_auc_std": round(cv.std(), 3),
                     "train_auc": round(tr_auc, 3)})
        over.append(overfit_text(name, tr_auc, cv.mean()))
    out.append(f"""## 4. Ensembles and 5-fold stratified cross-validation (training part only)
Test metrics at threshold 0.5. Random forest: 300 trees, oob_score=True. XGBoost: 300 trees, depth 4, learning rate 0.05.

{to_md(pd.DataFrame(rows), index=False)}

Random forest out-of-bag score (accuracy): {rf0.oob_score_:.4f}

Overfitting check (training AUC minus cross-validated AUC):
""" + "\n".join(f"- {o}" for o in over) + "\n")

    # ------------------------------------------------------------------ 5 tuning
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=SEED, n_jobs=1),
        {"n_estimators": [100, 300], "max_depth": [3, 5, 8], "min_samples_leaf": [1, 5, 10]},
        cv=skf, scoring="average_precision", n_jobs=-1)
    rf_grid.fit(X_tr, y_tr)
    xgb_space = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 5], "learning_rate": [0.03, 0.05, 0.1],
                 "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.7, 1.0]}
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1), xgb_space, n_iter=10,
        cv=skf, scoring="average_precision", random_state=SEED, n_jobs=-1)
    xgb_search.fit(X_tr, y_tr)
    tuned = {"Random forest (grid)": rf_grid, "XGBoost (randomized)": xgb_search}
    trow = []
    for name, s in tuned.items():
        p = s.best_estimator_.predict_proba(X_te)[:, 1]
        m = metrics(y_te, p)
        trow.append({"model": name, "cv_avg_precision": round(s.best_score_, 4),
                     **{k: round(v, 3) for k, v in m.items()},
                     "test_avg_precision": round(average_precision_score(y_te, p), 3)})
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champ = tuned[champ_name].best_estimator_
    n_xgb_space = int(np.prod([len(v) for v in xgb_space.values()]))
    out.append(f"""## 5. Hyperparameter tuning
Scoring metric: **average precision** (area under the precision-recall curve). With about 10% positives it rewards ranking true refunds above non-refunds and ignores the huge pool of true negatives, unlike accuracy. 5-fold stratified CV on the training part.

- Random forest GridSearchCV: {len(rf_grid.cv_results_['params'])} combinations x 5 folds = {len(rf_grid.cv_results_['params']) * 5} fits. best_params_: `{rf_grid.best_params_}`; CV average precision {rf_grid.best_score_:.4f}
- XGBoost RandomizedSearchCV: n_iter=10 combinations (out of {n_xgb_space} possible) x 5 folds = 50 fits. best_params_: `{xgb_search.best_params_}`; CV average precision {xgb_search.best_score_:.4f}

Test-set metrics of each best_estimator_ (threshold 0.5):

{to_md(pd.DataFrame(trow), index=False)}

**Champion: {champ_name}**, chosen by cross-validated average precision, not by test score.
""")

    # ------------------------------------------------------------------ 6 threshold + cost
    p_ch = champ.predict_proba(X_te)[:, 1]
    crow = []
    for t in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(y_te, (p_ch >= t).astype(int)).ravel()
        mt = metrics(y_te, p_ch, t)
        crow.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "precision": round(mt["precision"], 3), "recall": round(mt["recall"], 3),
                     "F1": round(mt["f1"], 3), "cost_INR": int(FP_COST * fp + FN_COST * fn)})
    cost = pd.DataFrame(crow)
    risk_thr = float(cost.loc[cost["cost_INR"].idxmin(), "threshold"])
    edge_note = (" The cost is lowest at the edge of the required grid, so an even lower threshold might cost less; "
                 "the brief limits the grid to 0.2-0.5.") if risk_thr == min(THRESHOLDS) else ""
    out.append(f"""## 6. Decision threshold with a cost
Cost model: each false positive INR {FP_COST}, each false negative INR {FN_COST}. Champion's predicted probabilities on the test set.

{to_md(cost, index=False)}

Cheapest threshold: **{risk_thr}** -> RISK_THRESHOLD. Limitation: this decision is made on the test set (one of the two allowed exceptions), so its cost estimate is slightly optimistic.{edge_note}
""")
    p_src = open("src/predict.py", encoding="utf-8").read()
    p_src = re.sub(r"(?m)^RISK_THRESHOLD = .*$", f"RISK_THRESHOLD = {risk_thr}", p_src)
    open("src/predict.py", "w", encoding="utf-8").write(p_src)

    # ------------------------------------------------------------------ 7 regularization + importance
    def lr_reg(penalty):
        kw = dict(C=0.1, solver="liblinear", max_iter=1000, random_state=SEED)
        if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8):
            kw["l1_ratio"] = 1.0 if penalty == "l1" else 0.0     # penalty= is deprecated from 1.8
        else:
            kw["penalty"] = penalty
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**kw))])
        return pipe.fit(X_tr, y_tr)
    reg = {}
    for pen in ("l2", "l1"):
        pipe = lr_reg(pen)
        coef = pd.Series(pipe.named_steps["clf"].coef_[0], index=feats)
        reg[pen] = (coef, roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1]))
    zero2 = int((reg["l2"][0] == 0).sum())
    zero1 = reg["l1"][0][reg["l1"][0] == 0].index.tolist()
    out.append(f"""## 7. Regularization and interpretation
Logistic regression with C=0.1 (same strength for both), solver `liblinear` (supports L1; the default lbfgs does not), standardised features.

- L2: {zero2} coefficients exactly zero of {len(feats)}; test ROC AUC {reg['l2'][1]:.3f}
- L1: {len(zero1)} coefficients exactly zero of {len(feats)}; test ROC AUC {reg['l1'][1]:.3f}
- Features removed by L1: {', '.join(zero1) if zero1 else 'none'}
""")
    rf_best = rf_grid.best_estimator_
    imp = pd.Series(rf_best.feature_importances_, index=feats).sort_values(ascending=False)
    top10 = imp.head(10).index.tolist()
    perm = permutation_importance(rf_best, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    pm = pd.Series(perm.importances_mean, index=feats)
    ps = pd.Series(perm.importances_std, index=feats)
    itab = pd.DataFrame({"feature": top10, "impurity_importance": imp[top10].round(4).values,
                         "permutation_auc_drop": pm[top10].round(4).values, "perm_std": ps[top10].round(4).values})
    itab["carries_signal"] = np.where(itab["permutation_auc_drop"] > 2 * itab["perm_std"], "yes", "no")
    nosig = itab.loc[itab["carries_signal"] == "no", "feature"].tolist()
    sig = itab.loc[itab["carries_signal"] == "yes", "feature"].tolist()
    business = (f"Business sense: yes. The features that carry real signal ({', '.join(sig)}) describe how late the delivery was "
                f"and how good the restaurant is, which are the main reasons customers ask for refunds. "
                f"The remaining top-ten columns ({', '.join(nosig) if nosig else 'none'}) rank high by impurity importance only because a forest "
                f"can split on continuous values many times; shuffling them barely moves the test AUC, so they carry no real signal.")
    out.append(f"""Random forest used for interpretation: the tuned grid-search forest ({rf_grid.best_params_}). Out-of-bag score (accuracy): **{rf_best.oob_score_:.4f}**.

Top ten features by impurity importance, with permutation importance on the test set (scoring="roc_auc", 10 repeats; for reporting only). A feature is marked as carrying signal when its mean AUC drop is more than twice its standard deviation.

{to_md(itab, index=False)}

Features among the ten with no real signal: {', '.join(nosig) if nosig else 'none'}.

{business}
""")

    # ------------------------------------------------------------------ 8 fairness
    te = df.loc[X_te.index]
    pred = (p_ch >= risk_thr).astype(int)
    frows = []
    for g in ["Metro", "Tier-2"]:
        mask = (te["city_tier"] == g).to_numpy()
        yt, yp = y_te.to_numpy()[mask], pred[mask]
        frows.append({"group": g, "test_orders": int(mask.sum()), "positives": int(yt.sum()),
                      "share_predicted_risky": round(float(yp.mean()), 3),
                      "recall": round(recall_score(yt, yp), 3),
                      "precision": round(precision_score(yt, yp, zero_division=0), 3)})
    ft = pd.DataFrame(frows)
    gap = {c: abs(ft.loc[0, c] - ft.loc[1, c]) for c in ["share_predicted_risky", "recall", "precision"]}
    base = te.groupby("city_tier")["refund_requested"].mean() * 100
    dly = te.groupby("city_tier")["delay_min"].mean()
    def verdict(g, limit=0.10):
        return "acceptable" if g <= limit else "not acceptable"
    fair = (f"Tier-2 orders are flagged more often ({ft.loc[1, 'share_predicted_risky']:.1%} vs {ft.loc[0, 'share_predicted_risky']:.1%}). "
            f"Their test refund rates are {base['Tier-2']:.1f}% vs {base['Metro']:.1f}%, while their mean delay is {dly['Tier-2']:.1f} vs {dly['Metro']:.1f} minutes, so the higher flag rate is mostly explained by later deliveries, which are the model's strongest signal. "
            f"I consider the demographic-parity gap {verdict(gap['share_predicted_risky'])} and the recall gap {verdict(gap['recall'])} for a proactive-check use "
            f"(limit used: 0.10), and the precision gap {verdict(gap['precision'])} on the same limit. "
            f"All gaps are indicative only: Tier-2 has {ft.loc[1, 'test_orders']} test orders and {ft.loc[1, 'positives']} positives, so one order changes its recall by about {100 / ft.loc[1, 'positives']:.1f} points. "
            f"Mitigation to try for any gap above the limit: choose a separate threshold per city tier on training data (or reweight Tier-2 rows during training) and re-check the gaps.")
    out.append(f"""## 8. Fairness check (city_tier, champion at RISK_THRESHOLD = {risk_thr})
{to_md(ft, index=False)}

Absolute gaps: share predicted risky {gap['share_predicted_risky']:.3f} (demographic parity), recall {gap['recall']:.3f}, precision {gap['precision']:.3f} (equalized odds).

{fair}
""")

    # ------------------------------------------------------------------ 9 versioning
    v1_name = max(cv_means, key=cv_means.get)
    v1_model = untuned[v1_name]
    today = datetime.date.today().isoformat()
    p1 = v1_model.predict_proba(X_te)[:, 1]
    m1, m2 = metrics(y_te, p1), metrics(y_te, p_ch, risk_thr)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": v1_model, "features": feats, "version": "v1", "name": v1_name}, "models/model_v1.pkl")
    joblib.dump({"model": champ, "features": feats, "version": "v2", "name": champ_name}, "models/model_v2.pkl")
    reg_md = f"""# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (threshold) | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split) | {v1_name} (untuned baseline, best untuned CV AUC {cv_means[v1_name]:.3f}) | {_short_params(v1_model)} | {m1['roc_auc']:.3f} | {m1['f1']:.3f} (0.5) | {today} |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split) | {champ_name} (champion by CV average precision) | {_short_params(champ)} | {m2['roc_auc']:.3f} | {m2['f1']:.3f} ({risk_thr}) | {today} |

Metrics are from docs/modelling_report.md. Each .pkl is a joblib dict with keys model, features, version, name.
"""
    open("models/model_registry.md", "w", encoding="utf-8").write(reg_md)
    out.append(f"""## 9. Versioning
v1 = {v1_name} (best untuned model by CV ROC AUC). v2 = {champ_name}. See models/model_registry.md.
""")

    open("docs/modelling_report.md", "w", encoding="utf-8").write("# Modelling report (Part B)\n\n" + "\n".join(out))
    print("\n".join(out[1:]))
    print("RISK_THRESHOLD ->", risk_thr)


def _short_params(est):
    est = est.named_steps["clf"] if hasattr(est, "named_steps") else est
    keep = ["n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "subsample", "colsample_bytree", "C"]
    p = est.get_params()
    return ", ".join(f"{k}={p[k]}" for k in keep if k in p and p[k] is not None)


if __name__ == "__main__":
    main()
