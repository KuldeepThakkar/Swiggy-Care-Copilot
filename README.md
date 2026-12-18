# Swiggy Care Copilot

## Overview
One Python repository, built in six connected Parts: (A) data audit, cleaning and features, (B) customer segments and a refund-risk model, (C) ticket text classification, (D) policy retrieval (RAG) with a deterministic mock LLM, (E) a tool-using care agent with memory, (F) a FastAPI service, request log and this model card. All data is **synthetic**, produced by `src/generate_data.py` (seed 2604); no real Swiggy or customer data is used, and no paid service, API key or deployment is needed.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
# macOS only, for XGBoost: brew install libomp
```
The sentence-embedding model all-MiniLM-L6-v2 is downloaded once from the public Hugging Face hub on first use and cached.

## How to reproduce
Run from the repository root, in this order:
```bash
python src/generate_data.py   # data/raw/orders.csv, tickets.csv, policies.md
python src/run_part_a.py      # Part A: orders_clean.csv, orders_features.csv, docs/data_audit.md, docs/eda_findings.md
python src/segments.py        # Part B: segments, orders_model.csv, models/segmenter.pkl
python src/train.py           # Part B: models, docs/modelling_report.md, model registry; rewrites RISK_THRESHOLD in src/predict.py
python src/train_text.py      # Part C: ticket classifiers, docs/text_report.md; rewrites CHOSEN_CLASSIFIER in src/text.py
python src/run_part_d.py      # Part D: policy store, prompts/system_prompt.md, docs/rag_report.md; rewrites MIN_SCORE in src/llm.py
python src/run_part_e.py      # Part E: docs/agent_report.md (12-turn session and 8 scenarios)
python src/run_part_f.py      # Part F: starts the API locally, writes docs/api_log.md
pytest -q                     # tests for Parts A-F
python -m uvicorn app:app --host 127.0.0.1 --port 8000   # serve the API (localhost only)
```
Three constants are written by the scripts above and must be committed after a run: `RISK_THRESHOLD` (src/predict.py), `CHOSEN_CLASSIFIER` (src/text.py) and `MIN_SCORE` (src/llm.py).

## Repository layout
```
README.md  requirements.txt  app.py
data/raw/        generator output (never edited)      data/processed/  all derived files
src/             data.py features.py segments.py train.py predict.py text.py train_text.py rag.py llm.py
                 tools.py memory.py agent.py generate_data.py run_part_a.py run_part_d.py run_part_e.py run_part_f.py
models/          model_v1.pkl model_v2.pkl segmenter.pkl ticket_tfidf_v1.pkl ticket_mlp_v1.pt model_registry.md
prompts/         system_prompt.md        tests/  pytest checks        notebooks/  optional
docs/            data_audit.md eda_findings.md modelling_report.md text_report.md rag_report.md agent_report.md api_log.md
```

## Versions used
- Python 3.13.7 
- NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.8.0, torch 2.9.1, sentence-transformers 6.3.0, nltk 3.10.4, simplemma 2.0.0
- XGBoost, joblib, FastAPI, uvicorn, pydantic, httpx and pytest: exact pins in `requirements.txt`
- Raw files are exactly what `src/generate_data.py` writes on the machine that ran it (on Windows the line endings are CRLF; the content is identical on other systems)
- Generated data: orders.csv 4,080 x 21 (80 exact duplicates, 4,000 unique orders), tickets.csv 900 x 4, policies.md 12 sections. Details in `docs/data_audit.md`.

## Results summary
All numbers are copied from the reports in `docs/`.

| Part | Item | Result | Source |
|---|---|---|---|
| B | Champion refund model | XGBoost (RandomizedSearchCV), chosen by CV average precision 0.410 | docs/modelling_report.md |
| B | Champion test ROC AUC | 0.792 | docs/modelling_report.md |
| B | At threshold 0.5 | precision 0.950, recall 0.224, F1 0.362 | docs/modelling_report.md |
| B | At RISK_THRESHOLD = 0.2 (cheapest, INR 6,495) | precision 0.354, recall 0.471, F1 0.404 | docs/modelling_report.md |
| C | TF-IDF + logistic regression, macro-F1 | 0.961 | docs/text_report.md |
| C | MiniLM + PyTorch network, macro-F1 (chosen for routing) | 0.978 | docs/text_report.md |
| D | Section chunks + embeddings | hit@1 10/12 (83%), hit@3 11/12 (92%) | docs/rag_report.md |
| D | Fixed 200-character chunks + embeddings | hit@1 10/12 (83%), hit@3 11/12 (92%) | docs/rag_report.md |
| D | Keyword baseline | hit@1 5/12 (42%), hit@3 6/12 (50%) | docs/rag_report.md |
| D | MIN_SCORE; out-of-scope refused | 0.207; 3/3 refused, 0/12 in-scope wrongly refused | docs/rag_report.md |

## Model card
**Intended use.** Help care managers (1) flag orders likely to end in a refund request so they can be checked proactively, (2) route incoming tickets to the right queue, and (3) answer care-policy questions with the exact policy that applies. It supports people; it does not make final refund or rejection decisions.

**Data.** Entirely synthetic (generator script with a fixed seed), imitating the structure of a food-delivery care operation. It is not Swiggy's data; the signal in it (delivery delay and restaurant rating drive refunds) was built in by the generator, so the scores below say little about real-world performance.

**Metrics.** Refund model: test ROC AUC 0.792; at the cost-chosen threshold 0.2, recall 0.471 and precision 0.354 (test set: 800 orders, 85 refunds). Ticket routing: test macro-F1 0.978 on 180 tickets. Policy retrieval: hit@1 10/12 on a small hand-labelled set.

**Fairness findings (city_tier, champion at threshold 0.2, test set).**

| group | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.123 | 0.448 | 0.385 |
| Tier-2 | 166 | 18 | 0.211 | 0.556 | 0.286 |

Gaps: demographic parity 0.088, recall 0.108, precision 0.099. Tier-2 orders are flagged more often largely because their deliveries are later (mean delay 18.5 vs 13.9 minutes) while refund rates are similar (10.8% vs 10.6%). With a 0.10 limit the recall gap is above it; Tier-2 has only 18 positives, so these gaps are indicative only. Mitigation to try: a separate threshold per city tier chosen on training data, then re-check.

**Known limitations.** Synthetic data; only `city_tier` was checked for fairness (not age, membership or payment mode); the refund model finds fewer than half of true refunds at the chosen threshold; the segmentation and cleaning statistics were computed on all rows (known simplification); the threshold, the ticket-classifier choice and MIN_SCORE were each chosen using the test set or the 15 evaluation questions (stated in the reports); the "LLM" is a deterministic mock, so answers are quoted policy text, not generated language; the agent's rules are keyword-based and will miss unusual phrasing.

**Human-oversight rule.** A person must review every order flagged high risk before any automatic rejection or refund denial (this follows policy P12). The API only returns a probability and a flag; it never rejects anything. Tickets unresolved for 48 hours go to a senior care executive (P12), and any answer of "No policy found for this question." must be handled by a person.

## Monitoring and retraining
| Signal | How to watch it | Trigger that starts retraining or review |
|---|---|---|
| Refund rate | weekly share of orders with a refund request vs the training rate of 10.7% | below 7% or above 14% for two consecutive weeks -> retrain the refund model and re-check the threshold |
| Delivery delay distribution | mean `delay_min` and share of orders 30+ minutes late (training mean about 15 min) | mean shifts by more than 5 minutes, or the 30+ minute share doubles -> retrain; also re-check P01 policy thresholds |
| Ticket category mix | share of each of the 6 categories vs 16.7% each in training | any category moves by more than 10 percentage points, or the share of low-confidence (< 0.6) triage results exceeds 15% -> retrain the ticket classifier |
| Model quality on fresh labels | ROC AUC on the latest month of labelled orders | below 0.70 (training cross-validated AUC is about 0.74) -> retrain |
| RAG refusals | share of `/ask` answers equal to "No policy found" | above 20%, or any edit to `policies.md` -> re-embed the store (`python src/run_part_d.py`) and re-check MIN_SCORE |

## Versioning
- **Under Git:** all code (`src/`, `app.py`, `tests/`), prompts, Markdown reports, the generator and `requirements.txt`, and the small synthetic raw files, because they are small text and reproducible.
- **Under a data-and-model version control system such as DVC (not set up in this project):** `models/*.pkl` and `*.pt`, the embedding and store files, and in a real deployment the raw and processed data. They are large or binary, change with every retrain, and diffs of them mean nothing; Git would only keep a pointer to each version.
- **Why code alone cannot reproduce a model:** a trained model is the product of code, the exact data version, the random seed and the library versions. The same code on a different data extract (or a different scikit-learn/XGBoost version) gives different parameters, thresholds and metrics, so the data version and the environment must be recorded next to the model. `models/model_registry.md` records the file, data and metrics of each version.

## Responsible AI checklist
| # | Item | Status | Where |
|---|---|---|---|
| 1 | Data representativeness | **Not met**: the data is synthetic and cannot represent real customers | docs/data_audit.md, Model card |
| 2 | Missing data and outliers handled | **Met**: median imputation, high-value orders flagged not deleted | docs/data_audit.md |
| 3 | Bias evaluated on all groups | **Not met**: only city_tier (Metro vs Tier-2) was evaluated | docs/modelling_report.md section 8 |
| 4 | Stability under cross-validation | **Met**: 5-fold stratified CV for all three models | docs/modelling_report.md sections 4-5 |
| 5 | Explainability | **Met**: L1/L2 coefficients, impurity and permutation importance | docs/modelling_report.md section 7 |
| 6 | Privacy | **Met for this project**: synthetic data, no real personal information, no secrets in the repo; a real deployment would need access control and data minimisation | Model card |
| 7 | Human oversight for high-risk decisions | **Met**: the API only flags, and a person reviews high-risk orders before any rejection | Model card, policy P12 |
| 8 | Continuous monitoring | **Not met**: signals and triggers are defined above, but no monitoring is implemented | Monitoring and retraining |
