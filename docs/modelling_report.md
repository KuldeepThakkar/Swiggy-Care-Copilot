# Modelling report (Part B)

## 1. Customer segments (K-Means)

Customer table: 1048 customers, columns ['orders_last_90d', 'avg_order_value_inr', 'customer_tenure_days'], standardised (StandardScaler fitted on all customers, a known simplification).

| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.634 | 0.534 |
| 3 | 465.906 | 0.700 |
| 4 | 362.448 | 0.582 |
| 5 | 305.233 | 0.578 |
| 6 | 260.350 | 0.492 |

**Choice of K = 3.** Silhouette peaks at K=3 (0.700) and falls sharply for K=4 (0.582) and beyond. Inertia drops by 68% from K=2 to K=3 but only 22% from K=3 to K=4, so the elbow is also at K=3. Both measures agree, and three groups are easy to explain to care managers.

### Segment profile
| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_refund_rate_pct |
|---|---|---|---|---|---|---|
| 0 | New low-frequency users | 366 | 2.221 | 325.948 | 60.986 | 11.407 |
| 1 | Frequent regulars | 412 | 14.005 | 278.585 | 704.573 | 9.904 |
| 2 | Premium occasional spenders | 270 | 5.122 | 740.004 | 510.993 | 12.778 |

## 2. Train/test split
80/20, stratified on refund_requested, random_state=42. Overall refund rate 10.675%.
Train rate 10.688%, test rate 10.625%. Segment one-hot columns: segment_0..segment_2. Number of model features: 35.

| class | train | test |
|---|---|---|
| 0 (no refund) | 2858 | 715 |
| 1 (refund) | 342 | 85 |

## 3. Baselines and the right metric
A model that always predicts "no refund" has test accuracy **0.8938**. Accuracy is a poor measure here because only about 10.6% of orders are refunds, so a model that never finds a refund still looks excellent while failing at the only job that matters. Precision, recall, F1 and ROC AUC look at the refund class directly.

Logistic regression (StandardScaler fitted on the training part inside a pipeline), threshold 0.5:

| true class | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 713 | 2 |
| actual 1 | 67 | 18 |

precision 0.900, recall 0.212, F1 0.343, ROC AUC 0.791

## 4. Ensembles and 5-fold stratified cross-validation (training part only)
Test metrics at threshold 0.5. Random forest: 300 trees, oob_score=True. XGBoost: 300 trees, depth 4, learning rate 0.05.

| model | precision | recall | f1 | roc_auc | cv_auc_mean | cv_auc_std | train_auc |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.900 | 0.212 | 0.343 | 0.791 | 0.764 | 0.024 | 0.787 |
| Random forest | 0.941 | 0.188 | 0.314 | 0.744 | 0.734 | 0.017 | 1.000 |
| XGBoost | 0.800 | 0.235 | 0.364 | 0.733 | 0.742 | 0.018 | 0.978 |

Random forest out-of-bag score (accuracy): 0.9059

Overfitting check (training AUC minus cross-validated AUC):
- Logistic regression: train AUC 0.787 vs CV AUC 0.764, gap 0.023 (no real overfitting).
- Random forest: train AUC 1.000 vs CV AUC 0.734, gap 0.266 (strong overfitting).
- XGBoost: train AUC 0.978 vs CV AUC 0.742, gap 0.235 (strong overfitting).

## 5. Hyperparameter tuning
Scoring metric: **average precision** (area under the precision-recall curve). With about 10% positives it rewards ranking true refunds above non-refunds and ignores the huge pool of true negatives, unlike accuracy. 5-fold stratified CV on the training part.

- Random forest GridSearchCV: 18 combinations x 5 folds = 90 fits. best_params_: `{'max_depth': 5, 'min_samples_leaf': 5, 'n_estimators': 300}`; CV average precision 0.4005
- XGBoost RandomizedSearchCV: n_iter=10 combinations (out of 216 possible) x 5 folds = 50 fits. best_params_: `{'subsample': 0.7, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 1.0}`; CV average precision 0.4104

Test-set metrics of each best_estimator_ (threshold 0.5):

| model | cv_avg_precision | precision | recall | f1 | roc_auc | test_avg_precision |
|---|---|---|---|---|---|---|
| Random forest (grid) | 0.401 | 1.000 | 0.176 | 0.300 | 0.781 | 0.464 |
| XGBoost (randomized) | 0.410 | 0.950 | 0.224 | 0.362 | 0.792 | 0.483 |

**Champion: XGBoost (randomized)**, chosen by cross-validated average precision, not by test score.

## 6. Decision threshold with a cost
Cost model: each false positive INR 15, each false negative INR 120. Champion's predicted probabilities on the test set.

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost_INR |
|---|---|---|---|---|---|---|---|---|
| 0.200 | 642 | 73 | 45 | 40 | 0.354 | 0.471 | 0.404 | 6495 |
| 0.300 | 693 | 22 | 56 | 29 | 0.569 | 0.341 | 0.426 | 7050 |
| 0.400 | 709 | 6 | 61 | 24 | 0.800 | 0.282 | 0.417 | 7410 |
| 0.500 | 714 | 1 | 66 | 19 | 0.950 | 0.224 | 0.362 | 7935 |

Cheapest threshold: **0.2** -> RISK_THRESHOLD. Limitation: this decision is made on the test set (one of the two allowed exceptions), so its cost estimate is slightly optimistic. The cost is lowest at the edge of the required grid, so an even lower threshold might cost less; the brief limits the grid to 0.2-0.5.

## 7. Regularization and interpretation
Logistic regression with C=0.1 (same strength for both), solver `liblinear` (supports L1; the default lbfgs does not), standardised features.

- L2: 0 coefficients exactly zero of 35; test ROC AUC 0.793
- L1: 23 coefficients exactly zero of 35; test ROC AUC 0.796
- Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2

Random forest used for interpretation: the tuned grid-search forest ({'max_depth': 5, 'min_samples_leaf': 5, 'n_estimators': 300}). Out-of-bag score (accuracy): **0.9050**.

Top ten features by impurity importance, with permutation importance on the test set (scoring="roc_auc", 10 repeats; for reporting only). A feature is marked as carrying signal when its mean AUC drop is more than twice its standard deviation.

| feature | impurity_importance | permutation_auc_drop | perm_std | carries_signal |
|---|---|---|---|---|
| delay_min | 0.282 | 0.031 | 0.014 | yes |
| delay_ratio | 0.203 | 0.045 | 0.018 | yes |
| actual_delivery_min | 0.191 | 0.013 | 0.006 | yes |
| restaurant_rating | 0.045 | 0.022 | 0.009 | yes |
| promised_eta_min | 0.029 | -0.002 | 0.004 | no |
| order_hour | 0.027 | -0.004 | 0.004 | no |
| value_per_item | 0.027 | 0.001 | 0.002 | no |
| delivery_distance_km | 0.027 | -0.000 | 0.002 | no |
| avg_order_value_inr | 0.021 | -0.001 | 0.003 | no |
| order_value_inr | 0.021 | 0.001 | 0.003 | no |

Features among the ten with no real signal: promised_eta_min, order_hour, value_per_item, delivery_distance_km, avg_order_value_inr, order_value_inr.

Business sense: yes. The features that carry real signal (delay_min, delay_ratio, actual_delivery_min, restaurant_rating) describe how late the delivery was and how good the restaurant is, which are the main reasons customers ask for refunds. The remaining top-ten columns (promised_eta_min, order_hour, value_per_item, delivery_distance_km, avg_order_value_inr, order_value_inr) rank high by impurity importance only because a forest can split on continuous values many times; shuffling them barely moves the test AUC, so they carry no real signal.

## 8. Fairness check (city_tier, champion at RISK_THRESHOLD = 0.2)
| group | test_orders | positives | share_predicted_risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.123 | 0.448 | 0.385 |
| Tier-2 | 166 | 18 | 0.211 | 0.556 | 0.286 |

Absolute gaps: share predicted risky 0.088 (demographic parity), recall 0.108, precision 0.099 (equalized odds).

Tier-2 orders are flagged more often (21.1% vs 12.3%). Their test refund rates are 10.8% vs 10.6%, while their mean delay is 18.5 vs 13.9 minutes, so the higher flag rate is mostly explained by later deliveries, which are the model's strongest signal. I consider the demographic-parity gap acceptable and the recall gap not acceptable for a proactive-check use (limit used: 0.10), and the precision gap acceptable on the same limit. All gaps are indicative only: Tier-2 has 166 test orders and 18 positives, so one order changes its recall by about 5.6 points. Mitigation to try for any gap above the limit: choose a separate threshold per city tier on training data (or reweight Tier-2 rows during training) and re-check the gaps.

## 9. Versioning
v1 = Logistic regression (best untuned model by CV ROC AUC). v2 = XGBoost (randomized). See models/model_registry.md.
