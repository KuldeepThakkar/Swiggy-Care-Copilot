# EDA findings

Computed on the 4000 unique orders (duplicates removed, missing values left missing, not filled).

## (a) Five-number summaries
| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95.000 | 245.000 | 311.000 | 429.000 | 8874.000 |
| delivery_distance_km | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| actual_delivery_min | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |

Skewness:
| column | skewness |
|---|---|
| order_value_inr | 12.594 |
| delivery_distance_km | 1.065 |
| actual_delivery_min | 2.599 |
| restaurant_rating | -0.137 |

Most skewed: **order_value_inr** (skewness 12.59). Reason: its maximum (8874.0) is 28.5x its median (311.0), so a long tail on the right pulls the mean above the median.

## (b) Outliers by the 1.5 x IQR rule
| column | lower_fence | upper_fence | outliers |
|---|---|---|---|
| order_value_inr | -31.000 | 705.000 | 410 |
| delivery_distance_km | -2.100 | 9.900 | 105 |
| actual_delivery_min | 9.000 | 89.000 | 105 |
| restaurant_rating | 2.650 | 5.450 | 12 |

## (c) Correlation with refund_requested (sorted by absolute value)
| column | corr_with_refund |
|---|---|
| actual_delivery_min | 0.332 |
| restaurant_rating | -0.123 |
| order_hour | 0.078 |
| items_count | 0.050 |
| avg_order_value_inr | 0.037 |
| orders_last_90d | -0.036 |
| customer_tenure_days | -0.018 |
| delivery_distance_km | 0.016 |
| promised_eta_min | 0.014 |
| customer_age | -0.007 |
| order_value_inr | 0.003 |

## (d) Refund rate (%) by group
**city_tier**

| city_tier | orders | refund_rate_pct |
|---|---|---|
| Metro | 3183 | 10.053 |
| Tier-2 | 817 | 13.097 |

**payment_mode**

| payment_mode | orders | refund_rate_pct |
|---|---|---|
| Card | 743 | 10.767 |
| Cash on Delivery | 694 | 12.104 |
| UPI | 2157 | 10.060 |
| Wallet | 406 | 11.330 |

**weather**

| weather | orders | refund_rate_pct |
|---|---|---|
| Clear | 3230 | 9.721 |
| Rain | 770 | 14.675 |
