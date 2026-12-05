"""build_retention_priority.py -- Part C, Task 4: Revenue at Risk & Retention Priority.

Inputs:
- outputs/test_scores.csv (480 Part B test subscribers + churn_probability)
- data/clean/subscribers.csv (predictors + actual churned outcome)
- outputs/segments.csv (segment_name per subscriber)
- outputs/ridge_spend_model.joblib (fitted Ridge spend pipeline)
- outputs/spend_model_metadata.json (predictor column list)

Outputs:
- outputs/retention_priority.csv (top 15 test subscribers ranked by revenue_at_risk_inr)
- reports/revenue_at_risk_report.txt
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


# Relative paths based on project root
TEST_SCORES_PATH = Path("outputs") / "test_scores.csv"
CLEAN_SUBSCRIBERS_PATH = Path("data") / "clean" / "subscribers.csv"
SEGMENTS_PATH = Path("outputs") / "segments.csv"
RIDGE_MODEL_PATH = Path("outputs") / "ridge_spend_model.joblib"
SPEND_METADATA_PATH = Path("outputs") / "spend_model_metadata.json"

RETENTION_PRIORITY_PATH = Path("outputs") / "retention_priority.csv"
REPORT_PATH = Path("reports") / "revenue_at_risk_report.txt"

PRIORITY_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]


def main():
    for path in (
        TEST_SCORES_PATH,
        CLEAN_SUBSCRIBERS_PATH,
        SEGMENTS_PATH,
        RIDGE_MODEL_PATH,
        SPEND_METADATA_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    test_scores = pd.read_csv(TEST_SCORES_PATH)
    subscribers = pd.read_csv(CLEAN_SUBSCRIBERS_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)
    ridge_model = joblib.load(RIDGE_MODEL_PATH)
    spend_meta = json.loads(SPEND_METADATA_PATH.read_text(encoding="utf-8"))
    predictors = spend_meta["predictors"]

    assert len(test_scores) == 480, f"Expected 480 test subscribers, got {len(test_scores)}"
    assert test_scores["subscriber_id"].nunique() == 480

    # Preserve exact test subscriber IDs and order from test_scores.csv;
    # obtain actual churned labels and predictor features from data/clean/subscribers.csv
    merged = (
        test_scores[["subscriber_id", "churn_probability"]]
        .merge(
            subscribers[["subscriber_id", "churned"] + predictors],
            on="subscriber_id",
            how="left",
            sort=False,
        )
        .merge(
            segments[["subscriber_id", "segment_name"]],
            on="subscriber_id",
            how="left",
            sort=False,
        )
    )

    assert len(merged) == 480, "Join altered test subscriber row count"
    assert merged["subscriber_id"].tolist() == test_scores["subscriber_id"].tolist(), (
        "Test subscriber ID order changed during merge"
    )
    assert merged[["churned", "segment_name"] + predictors].isna().sum().sum() == 0

    # Predict next_cycle_recharge_inr for ALL 480 test subscribers (including churners)
    predicted_spend = ridge_model.predict(merged[predictors])
    merged["predicted_next_recharge_inr"] = np.round(predicted_spend, 2)
    merged["revenue_at_risk_inr"] = np.round(
        merged["churn_probability"] * merged["predicted_next_recharge_inr"], 2
    )

    # Rank descending by revenue_at_risk_inr and take top 15
    ranked = merged.sort_values(
        by=["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]
    ).reset_index(drop=True)
    top15 = ranked.head(15)[PRIORITY_COLUMNS].copy()
    top15["churned"] = top15["churned"].astype(int)

    # Assertions
    assert len(top15) == 15, f"Expected 15 rows in retention_priority.csv, got {len(top15)}"
    assert list(top15.columns) == PRIORITY_COLUMNS
    actual_churned_top15 = int((top15["churned"] == 1).sum())
    total_rar_top15 = float(top15["revenue_at_risk_inr"].sum())
    total_rar_all_480 = float(merged["revenue_at_risk_inr"].sum())
    assert actual_churned_top15 >= 9, (
        f"Expected at least 9 actual churners in top 15, got {actual_churned_top15}"
    )

    # Save retention_priority.csv
    RETENTION_PRIORITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    top15.to_csv(RETENTION_PRIORITY_PATH, index=False)

    # Build report
    seg_breakdown = top15.groupby("segment_name")["subscriber_id"].count().to_dict()
    lines = [
        "=" * 78,
        "PART C — TASK 4: REVENUE AT RISK & RETENTION PRIORITY REPORT",
        "=" * 78,
        f"Test subscribers scored        : {len(merged)}",
        f"Total RAR across all 480 test  : INR {total_rar_all_480:,.2f}",
        f"Top 15 total revenue at risk   : INR {total_rar_top15:,.2f}",
        f"Actual churned among top 15    : {actual_churned_top15} / 15 ({(actual_churned_top15 / 15) * 100:.1f}%)",
        f"Top 15 segment breakdown       : {seg_breakdown}",
        f"Saved output CSV               : {RETENTION_PRIORITY_PATH}",
        "",
        "TOP 15 TEST SUBSCRIBERS BY REVENUE AT RISK:",
        "-" * 78,
        top15.to_string(index=False),
        "",
        "NOTE: The retention priority list is built from Part B test subscribers whose",
        "outcomes are already known; it is illustrative and not a forward-looking evaluation.",
        "=" * 78,
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
