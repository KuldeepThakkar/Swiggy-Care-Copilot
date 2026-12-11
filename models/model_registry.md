# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (threshold) | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split) | Logistic regression (untuned baseline, best untuned CV AUC 0.764) | C=1.0 | 0.791 | 0.343 (0.5) | 2026-12-11 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split) | XGBoost (randomized) (champion by CV average precision) | n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=1.0 | 0.792 | 0.404 (0.2) | 2026-12-11 |

Metrics are from docs/modelling_report.md. Each .pkl is a joblib dict with keys model, features, version, name.
