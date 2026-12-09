"""Part A: reading, auditing and cleaning the raw care data."""
import pandas as pd

DATE_FORMAT = "%d-%m-%Y"


def read_orders(path):
    """Read orders.csv as-is (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read tickets.csv as-is."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate-row count and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Return (Q1, Q3, lower_fence, upper_fence) using the 1.5 x IQR rule (NaNs ignored)."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Dedupe, parse dates, impute rating/age with the median, flag high-value orders.

    - exact duplicate rows removed, first occurrence kept
    - order_date -> datetime with explicit format DD-MM-YYYY
    - restaurant_rating, customer_age: filled with the median (robust, keeps scale)
    - is_high_value_order: True where order_value_inr is outside the IQR fences (flagged, not deleted)
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ("restaurant_rating", "customer_age"):
        out[col] = out[col].fillna(out[col].median())
    _, _, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    return out


def to_md(df, index=True, floatfmt=".3f"):
    """Render a DataFrame/Series as a Markdown table (no tabulate dependency)."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.copy()
    if index:
        df = df.reset_index()
    def fmt(v):
        return f"{v:{floatfmt}}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)
