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
