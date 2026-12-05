"""features.py -- Shared Part B / Part D feature engineering for subscriber churn scoring.

Builds one modelling row per subscriber from clean subscribers and recharges
data within the six-month observation window (2025-10-01 through 2026-03-31).
"""

import pandas as pd


WINDOW_START = pd.Timestamp("2025-10-01")
OBSERVATION_CUTOFF = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]

ID_COLUMN = "subscriber_id"
TARGET_COLUMN = "churned"


def build_modelling_table(
    subscribers_df: pd.DataFrame, recharges_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Engineer 6-month recharge features up to 2026-03-31 and return approved modelling table."""
    recharges = recharges_df.copy()
    recharges["recharge_dt"] = pd.to_datetime(recharges["recharge_date"], errors="raise")

    # Enforce the 6-month observation window: Oct 1, 2025 through Mar 31, 2026
    after_cutoff_rows = int((recharges["recharge_dt"] > OBSERVATION_CUTOFF).sum())
    window_recharges = recharges.loc[
        (recharges["recharge_dt"] >= WINDOW_START)
        & (recharges["recharge_dt"] <= OBSERVATION_CUTOFF)
    ].copy()

    # Aggregate successful transactions in window
    success_agg = (
        window_recharges.loc[window_recharges["status"] == "success"]
        .groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_dt", "max"),
        )
    )

    # Aggregate failed transactions in window
    failed_agg = (
        window_recharges.loc[window_recharges["status"] == "failed"]
        .groupby("subscriber_id", as_index=False)
        .agg(n_failed_6m=("recharge_id", "count"))
    )

    # Left-join onto subscribers preserving exact subscriber row count and order
    merged = (
        subscribers_df
        .merge(success_agg, on="subscriber_id", how="left")
        .merge(failed_agg, on="subscriber_id", how="left")
    )

    # Subscribers without matching transactions get 0 counts; recency_days stays NaN
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype("int64")
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype("int64")
    merged["recency_days"] = (OBSERVATION_CUTOFF - merged["last_success_date"]).dt.days

    # Keep only identifier + 12 numerical + 4 categorical + target in the approved table
    approved_columns = [ID_COLUMN] + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    modelling_df = merged[approved_columns].copy()

    feature_info = {
        "total_recharges_read": len(recharges),
        "recharges_after_cutoff": after_cutoff_rows,
        "recharges_in_window": len(window_recharges),
        "modelling_rows": len(modelling_df),
        "recency_days_missing": int(modelling_df["recency_days"].isna().sum()),
        "age_missing": int(modelling_df["age"].isna().sum()),
        "payment_mode_missing": int(modelling_df["payment_mode"].isna().sum()),
        "churned_count": int((modelling_df[TARGET_COLUMN] == 1).sum()),
        "retained_count": int((modelling_df[TARGET_COLUMN] == 0).sum()),
    }
    return modelling_df, feature_info
