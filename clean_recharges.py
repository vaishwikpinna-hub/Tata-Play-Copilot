"""clean_recharges.py -- Part A, Task 4: Clean the raw recharge dataset.

Reads data/raw/recharges.csv, data/raw/plans.csv, and the already-cleaned
data/clean/subscribers.csv (from Task 3) without modifying any raw files or
regenerating subscribers.csv.

Outputs:
- data/clean/recharges.csv
- data/clean/plans.csv (exact copy of data/raw/plans.csv)
- reports/recharge_cleaning_report.txt
"""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd


# Relative paths based on the project root
RAW_RECHARGES_PATH = Path("data") / "raw" / "recharges.csv"
RAW_PLANS_PATH = Path("data") / "raw" / "plans.csv"
CLEAN_SUBSCRIBERS_PATH = Path("data") / "clean" / "subscribers.csv"
CLEAN_RECHARGES_PATH = Path("data") / "clean" / "recharges.csv"
CLEAN_PLANS_PATH = Path("data") / "clean" / "plans.csv"
REPORT_PATH = Path("reports") / "recharge_cleaning_report.txt"

ALLOWED_STATUSES = ("success", "failed", "pending")


def clean_recharges(
    raw_df: pd.DataFrame, subscribers_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Clean raw recharge transactions using the cleaned subscribers reference table."""
    original_rows = len(raw_df)
    raw_distinct_statuses = int(raw_df["status"].nunique(dropna=True))

    # 1. Remove exact duplicate recharge rows
    df = raw_df.drop_duplicates().copy()
    duplicates_removed = original_rows - len(df)

    # 2. Remove rows whose subscriber_id is missing or absent from cleaned subscribers
    valid_subscriber_ids = set(subscribers_df["subscriber_id"].dropna())
    known_sub_mask = df["subscriber_id"].isin(valid_subscriber_ids)
    unknown_subscriber_rows_removed = int((~known_sub_mask).sum())
    df = df.loc[known_sub_mask].copy()

    # 3. Standardise the status column to lowercase (success, failed, pending)
    df["status"] = df["status"].astype("string").str.strip().str.lower()
    invalid_statuses = set(df["status"].dropna().unique()) - set(ALLOWED_STATUSES)
    if invalid_statuses or df["status"].isna().any():
        raise ValueError(f"Unexpected status values found after standardisation: {invalid_statuses}")

    # 4. Convert amount_inr to numeric; non-numeric values (e.g., "INR 498") become NaN
    numeric_amount = pd.to_numeric(df["amount_inr"], errors="coerce")
    unparseable_mask = numeric_amount.isna()
    amounts_rebuilt = int(unparseable_mask.sum())

    # 5. Replace unparseable amounts with the subscriber's monthly_recharge_inr
    monthly_recharge_lookup = subscribers_df.set_index("subscriber_id")["monthly_recharge_inr"]
    fallback_amounts = pd.to_numeric(df.loc[unparseable_mask, "subscriber_id"].map(monthly_recharge_lookup))

    if fallback_amounts.isna().any():
        raise ValueError("Unable to rebuild some amount_inr values from cleaned subscribers.")

    df["amount_inr"] = numeric_amount
    df.loc[unparseable_mask, "amount_inr"] = fallback_amounts

    # Store amount_inr as integer when all amounts are whole rupees, otherwise float
    if np.all(np.isfinite(df["amount_inr"])) and np.all(df["amount_inr"] % 1 == 0):
        df["amount_inr"] = df["amount_inr"].astype("int64")

    # 6. Convert recharge_date to datetime and format consistently as ISO YYYY-MM-DD
    parsed_dates = pd.to_datetime(df["recharge_date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates > 0:
        raise ValueError(f"Found {invalid_dates} unparseable recharge_date values.")

    df["recharge_date"] = parsed_dates
    min_date = df["recharge_date"].min().strftime("%Y-%m-%d")
    max_date = df["recharge_date"].max().strftime("%Y-%m-%d")

    metrics = {
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "unknown_subscriber_rows_removed": unknown_subscriber_rows_removed,
        "amounts_rebuilt": amounts_rebuilt,
        "raw_distinct_statuses": raw_distinct_statuses,
        "min_date": min_date,
        "max_date": max_date,
    }
    return df, metrics


def validate_cleaned_recharges(
    df: pd.DataFrame, subscribers_df: pd.DataFrame, metrics: dict
) -> dict:
    """Validate cleaned recharge dataframe against all assignment reference figures."""
    final_rows = len(df)
    status_counts = df["status"].value_counts().to_dict()
    success_count = int(status_counts.get("success", 0))
    failed_count = int(status_counts.get("failed", 0))
    pending_count = int(status_counts.get("pending", 0))
    successful_total = int(round(float(df.loc[df["status"] == "success", "amount_inr"].sum())))

    valid_subscriber_ids = set(subscribers_df["subscriber_id"].dropna())
    invalid_sub_refs = int((~df["subscriber_id"].isin(valid_subscriber_ids)).sum())

    # Reference count assertions
    assert metrics["original_rows"] == 13055, (
        f"Expected 13055 original rows, got {metrics['original_rows']}"
    )
    assert metrics["duplicates_removed"] == 60, (
        f"Expected 60 duplicates removed, got {metrics['duplicates_removed']}"
    )
    assert metrics["unknown_subscriber_rows_removed"] == 10, (
        f"Expected 10 unknown subscriber rows removed, got {metrics['unknown_subscriber_rows_removed']}"
    )
    assert final_rows == 12985, f"Expected 12985 final rows, got {final_rows}"
    assert int(df.duplicated().sum()) == 0, "Cleaned recharges still contain duplicate rows"
    assert invalid_sub_refs == 0, f"Found {invalid_sub_refs} invalid subscriber_id references"
    assert df["subscriber_id"].isna().sum() == 0, "Found missing subscriber_id values"

    assert metrics["amounts_rebuilt"] == 364, (
        f"Expected 364 rebuilt amounts, got {metrics['amounts_rebuilt']}"
    )
    assert pd.api.types.is_numeric_dtype(df["amount_inr"]), "amount_inr must be numeric"
    assert df["amount_inr"].isna().sum() == 0, "amount_inr contains missing values"

    assert set(status_counts.keys()) == set(ALLOWED_STATUSES), (
        f"Unexpected status keys: {set(status_counts.keys())}"
    )
    assert success_count == 11442, f"Expected 11442 success rows, got {success_count}"
    assert failed_count == 1422, f"Expected 1422 failed rows, got {failed_count}"
    assert pending_count == 121, f"Expected 121 pending rows, got {pending_count}"
    assert successful_total == 6457573, (
        f"Expected successful total 6457573, got {successful_total}"
    )

    assert pd.api.types.is_datetime64_any_dtype(df["recharge_date"]), (
        "recharge_date must be a datetime column before export"
    )
    assert df["recharge_date"].isna().sum() == 0, "recharge_date contains NaT values"

    return {
        "final_rows": final_rows,
        "status_counts": status_counts,
        "success_count": success_count,
        "failed_count": failed_count,
        "pending_count": pending_count,
        "successful_total": successful_total,
        "invalid_subscriber_refs": invalid_sub_refs,
    }


def build_report(df: pd.DataFrame, metrics: dict, validated: dict) -> str:
    """Build a detailed recharge cleaning report from actual computed dataframe values."""
    lines = []
    lines.append("=" * 65)
    lines.append("RECHARGE DATA CLEANING REPORT")
    lines.append("=" * 65)
    lines.append(f"Raw recharges input  : {RAW_RECHARGES_PATH}")
    lines.append(f"Subscribers lookup   : {CLEAN_SUBSCRIBERS_PATH}")
    lines.append(f"Cleaned output       : {CLEAN_RECHARGES_PATH}")
    lines.append(f"Plans table copied   : {CLEAN_PLANS_PATH}")
    lines.append("")

    lines.append("1. ROW COUNTS & DEDUPLICATION")
    lines.append("-" * 65)
    lines.append(f"Original recharge rows         : {metrics['original_rows']:,}")
    lines.append(f"Exact duplicate rows removed   : {metrics['duplicates_removed']:,}")
    lines.append(f"Unknown subscriber rows removed: {metrics['unknown_subscriber_rows_removed']:,}")
    lines.append(f"Final recharge rows            : {validated['final_rows']:,}")
    lines.append(f"Invalid subscriber references  : {validated['invalid_subscriber_refs']}")
    lines.append(f"Distinct subscribers in clean  : {df['subscriber_id'].nunique():,}")
    lines.append("")

    lines.append("2. STATUS STANDARDISATION")
    lines.append("-" * 65)
    lines.append(f"Raw distinct status spellings  : {metrics['raw_distinct_statuses']}")
    lines.append(f"Clean canonical values         : {df['status'].nunique()}")
    for status_name in ALLOWED_STATUSES:
        count = validated["status_counts"].get(status_name, 0)
        pct = (count / validated["final_rows"]) * 100
        lines.append(f"  {status_name:<10}: {count:,} ({pct:.2f}%)")
    lines.append("")

    lines.append("3. AMOUNT_INR CLEANING & REBUILD")
    lines.append("-" * 65)
    lines.append(f"Amount values rebuilt          : {metrics['amounts_rebuilt']:,}")
    lines.append(f"Cleaned amount_inr dtype       : {df['amount_inr'].dtype}")
    lines.append(f"Min / Max amount_inr           : INR {df['amount_inr'].min():,} / INR {df['amount_inr'].max():,}")
    lines.append(f"Successful transactions total  : INR {validated['successful_total']:,}")
    lines.append("")

    lines.append("4. RECHARGE_DATE CONVERSION")
    lines.append("-" * 65)
    lines.append(f"In-memory dtype                : {df['recharge_date'].dtype}")
    lines.append("CSV export format              : YYYY-MM-DD (ISO 8601)")
    lines.append(f"Date range                     : {metrics['min_date']} to {metrics['max_date']}")
    lines.append("")

    lines.append("5. DATA TYPES & MISSING VALUES (CLEANED RECHARGES)")
    lines.append("-" * 65)
    summary_df = pd.DataFrame({
        "Dtype": df.dtypes.astype(str),
        "Missing Count": df.isna().sum(),
    })
    lines.append(summary_df.to_string())
    lines.append("")

    lines.append("6. VALIDATION STATUS")
    lines.append("-" * 65)
    lines.append("All assignment reference assertions PASSED.")
    lines.append("=" * 65)
    return "\n".join(lines) + "\n"


def main():
    # Ensure required input files exist (including Task 3 output)
    for required_path in (RAW_RECHARGES_PATH, RAW_PLANS_PATH, CLEAN_SUBSCRIBERS_PATH):
        if not required_path.exists():
            raise FileNotFoundError(f"Required input file not found: {required_path}")

    # Load raw recharges and cleaned subscribers (never modifying raw files or subscribers.csv)
    raw_recharges_df = pd.read_csv(RAW_RECHARGES_PATH)
    clean_subscribers_df = pd.read_csv(CLEAN_SUBSCRIBERS_PATH)

    # Clean and validate recharges
    clean_df, metrics = clean_recharges(raw_recharges_df, clean_subscribers_df)
    validated = validate_cleaned_recharges(clean_df, clean_subscribers_df, metrics)

    # Prepare clean directory
    CLEAN_RECHARGES_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned recharges with dates explicitly formatted in ISO YYYY-MM-DD
    export_df = clean_df.copy()
    export_df["recharge_date"] = export_df["recharge_date"].dt.strftime("%Y-%m-%d")
    export_df.to_csv(CLEAN_RECHARGES_PATH, index=False)

    # Copy original plans.csv unchanged into data/clean/plans.csv
    shutil.copyfile(RAW_PLANS_PATH, CLEAN_PLANS_PATH)

    # Build and save detailed cleaning report
    report_text = build_report(clean_df, metrics, validated)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    # Verify all three clean tables exist on disk
    for clean_file in (CLEAN_SUBSCRIBERS_PATH, CLEAN_RECHARGES_PATH, CLEAN_PLANS_PATH):
        assert clean_file.exists(), f"Expected clean output missing: {clean_file}"

    print(report_text)
    print(f"Cleaned recharges saved to: {CLEAN_RECHARGES_PATH}")
    print(f"Copied plans table to     : {CLEAN_PLANS_PATH}")
    print(f"Cleaning report saved to  : {REPORT_PATH}")


if __name__ == "__main__":
    main()
