# Data audit (orders.csv)

Python 3.13.7, NumPy 2.5.5, pandas 3.1.1.

## Raw shape
4080 rows x 21 columns. Fully duplicated rows: **80**.

## Data types
| column | dtype |
|---|---|
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

## Missing values per column (raw)
| column | missing |
|---|---|
| restaurant_rating | 169 |
| customer_age | 195 |

(All other columns have 0 missing values.)

## describe() of numeric columns (raw)
| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.000 | 17.283 | 3.780 | 10.000 | 14.000 | 18.000 | 20.000 | 23.000 |
| items_count | 4080.000 | 3.589 | 1.584 | 1.000 | 2.000 | 3.000 | 5.000 | 9.000 |
| order_value_inr | 4080.000 | 397.344 | 370.400 | 95.000 | 244.750 | 312.000 | 430.000 | 8874.000 |
| delivery_distance_km | 4080.000 | 4.132 | 2.369 | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| promised_eta_min | 4080.000 | 36.512 | 9.917 | 15.000 | 29.000 | 35.000 | 42.000 | 80.000 |
| actual_delivery_min | 4080.000 | 50.958 | 18.840 | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 3911.000 | 4.084 | 0.492 | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |
| customer_age | 3885.000 | 40.798 | 13.889 | 18.000 | 28.000 | 41.000 | 53.000 | 65.000 |
| customer_tenure_days | 4080.000 | 557.574 | 293.422 | 3.000 | 417.750 | 588.000 | 755.000 | 1309.000 |
| orders_last_90d | 4080.000 | 10.913 | 5.775 | 1.000 | 5.000 | 13.000 | 15.000 | 22.000 |
| avg_order_value_inr | 4080.000 | 370.720 | 184.174 | 156.000 | 262.000 | 298.500 | 355.000 | 963.000 |
| refund_requested | 4080.000 | 0.107 | 0.309 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

## Cleaning choices
- **Duplicates:** 80 exact duplicate rows removed, first occurrence kept -> 4000 unique orders.
- **order_date:** parsed with explicit format `%d-%m-%Y` (a day-first text date would be silently misread by a default parser).
- **restaurant_rating:** missing filled with the **median** (4.1). Median chosen because it is robust to the few extreme ratings and matches a typical rating; mean and median are almost equal here, so the choice is low-risk.
- **customer_age:** missing filled with the **median** (41.0). Median is robust and gives a realistic integer-like age; imputing does not create ages outside 18-65.
- **is_high_value_order:** True when order_value_inr is outside [-31.0, 705.0] (1.5 x IQR rule, Q1=245.0, Q3=429.0). 410 orders flagged (10.2%). **Flagged, not deleted:** only 8 values are injected errors; the rest are genuine high-spend customers (the 'premium' customer type), so deleting them would remove real behaviour and bias the model towards cheap orders. The flag lets the model and humans use the information.

## Feature engineering notes
- **distance_band edges:** [0, 2, 4, 6, 8, 10, 14.0001] with labels ['0-2km', '2-4km', '4-6km', '6-8km', '8-10km', '10km+']; lowest edge included, the top edge is above the generator's 14 km clip, so every row lands in a band.
- **membership_level_code:** explicit mapping Basic=0, Silver=1, Gold=2. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which places Gold below Silver. A model or distance measure would then see a false ordering of the tiers.
- **No scaling in build_features:** scaling statistics (mean/std) must come from the training rows only. Fitting a scaler here would use test rows to compute those statistics and leak information, so scaling is done inside the Part B pipeline after the split. Known simplification: the cleaning statistics (medians, IQR fences) and, in Part B, the segmentation are computed on all rows by design.
- **One-hot columns** use fixed category lists, so a single order at serving time gets the same columns as the training table.

## Output check
clean_orders: 4000 rows, 0 missing cells, order_id unique = True.
build_features: 44 columns.
