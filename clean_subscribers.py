"""clean_subscribers.py -- Part A, Task 3: Clean the raw subscriber dataset.

Reads data/raw/subscribers.csv (without modifying it), applies standard cleaning
rules, validates the cleaned dataframe against reference figures, saves the
cleaned CSV to data/clean/subscribers.csv, and writes a detailed report to
reports/subscriber_cleaning_report.txt.
"""

from pathlib import Path
import numpy as np
import pandas as pd


# Relative paths based on the project root
RAW_PATH = Path("data") / "raw" / "subscribers.csv"
CLEAN_PATH = Path("data") / "clean" / "subscribers.csv"
REPORT_PATH = Path("reports") / "subscriber_cleaning_report.txt"

# Canonical city names and known raw aliases (all keys lowercase for matching)
CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
}

CANONICAL_CITIES = [
    "Mumbai",
    "Delhi",
    "Chennai",
    "Bengaluru",
    "Hyderabad",
    "Pune",
    "Kolkata",
]

# Canonical auto_renew values (all keys lowercase for matching)
AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def clean_subscribers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw subscriber data and collect summary metrics."""
    # Capture raw metrics before cleaning
    raw_rows = len(raw_df)
    duplicate_rows = int(raw_df.duplicated().sum())
    raw_city_variants = int(raw_df["city"].nunique(dropna=True))
    raw_auto_renew_variants = int(raw_df["auto_renew"].nunique(dropna=True))

    # 1. Remove exact duplicate rows (keep the first occurrence)
    df = raw_df.drop_duplicates().copy()
    rows_after_dedup = len(df)

    # 2. Standardise the city column into the seven canonical names
    #    Strip leading/trailing spaces and lowercase before looking up aliases
    city_normalized = df["city"].astype("string").str.strip().str.lower()
    df["city"] = city_normalized.map(CITY_MAP)

    unmapped_cities = df["city"].isna().sum()
    if unmapped_cities > 0:
        bad_vals = raw_df.loc[df.index[df["city"].isna()], "city"].unique().tolist()
        raise ValueError(f"Found unmapped city values: {bad_vals}")

    # 3. Standardise auto_renew into 'Yes' and 'No'
    #    Trim spaces and ignore case before mapping Y/yes -> Yes and N/no -> No
    auto_normalized = df["auto_renew"].astype("string").str.strip().str.lower()
    df["auto_renew"] = auto_normalized.map(AUTO_RENEW_MAP)

    unmapped_auto = df["auto_renew"].isna().sum()
    if unmapped_auto > 0:
        bad_vals = raw_df.loc[df.index[df["auto_renew"].isna()], "auto_renew"].unique().tolist()
        raise ValueError(f"Found unmapped auto_renew values: {bad_vals}")

    # 4. Convert age to numeric and set impossible values (< 10 or > 100) to NaN
    #    Existing missing values remain NaN; no imputation is performed
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    existing_missing_age = int(df["age"].isna().sum())
    out_of_range_mask = df["age"].notna() & ((df["age"] < 10) | (df["age"] > 100))
    out_of_range_ages = df.loc[out_of_range_mask, "age"].tolist()
    df.loc[out_of_range_mask, "age"] = np.nan

    # 5. Preserve payment_mode and its missing values without filling
    #    Normalize blank/whitespace-only strings only if needed; keep NaN intact
    missing_payment_mode = int(df["payment_mode"].isna().sum())

    metrics = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_dedup": rows_after_dedup,
        "raw_city_variants": raw_city_variants,
        "raw_auto_renew_variants": raw_auto_renew_variants,
        "existing_missing_age_after_dedup": existing_missing_age,
        "out_of_range_age_count": len(out_of_range_ages),
        "out_of_range_age_values": sorted(out_of_range_ages),
        "missing_payment_mode": missing_payment_mode,
    }
    return df, metrics


def validate_cleaned_data(df: pd.DataFrame) -> dict:
    """Validate cleaned dataframe against the assignment reference figures."""
    actual_rows = len(df)
    actual_city_counts = df["city"].value_counts().to_dict()
    actual_auto_renew_counts = df["auto_renew"].value_counts().to_dict()
    actual_missing_age = int(df["age"].isna().sum())
    actual_missing_payment = int(df["payment_mode"].isna().sum())
    actual_churned = int((df["churned"] == 1).sum())
    actual_churn_rate = round((actual_churned / actual_rows) * 100, 2)

    # Verify exact row count and absence of remaining duplicates
    assert actual_rows == 2400, f"Expected 2400 rows, got {actual_rows}"
    assert int(df.duplicated().sum()) == 0, "Cleaned data still contains exact duplicates"

    # Verify canonical city set and exact city counts
    expected_city_counts = {
        "Mumbai": 524,
        "Delhi": 436,
        "Chennai": 391,
        "Bengaluru": 386,
        "Hyderabad": 262,
        "Pune": 245,
        "Kolkata": 156,
    }
    assert set(actual_city_counts.keys()) == set(CANONICAL_CITIES), (
        f"Unexpected city categories: {set(actual_city_counts.keys())}"
    )
    for city, expected_count in expected_city_counts.items():
        got = actual_city_counts.get(city, 0)
        assert got == expected_count, f"City '{city}': expected {expected_count}, got {got}"

    # Verify auto_renew categories and exact counts
    expected_auto_renew = {"No": 1355, "Yes": 1045}
    assert set(actual_auto_renew_counts.keys()) == {"Yes", "No"}, (
        f"Unexpected auto_renew values: {set(actual_auto_renew_counts.keys())}"
    )
    for val, expected_count in expected_auto_renew.items():
        got = actual_auto_renew_counts.get(val, 0)
        assert got == expected_count, f"auto_renew '{val}': expected {expected_count}, got {got}"

    # Verify age numeric dtype, valid bounds on non-missing ages, and missing count
    assert pd.api.types.is_numeric_dtype(df["age"]), "age column must be numeric"
    valid_ages = df["age"].dropna()
    assert ((valid_ages >= 10) & (valid_ages <= 100)).all(), "Found age outside [10, 100]"
    assert actual_missing_age == 104, f"Expected 104 missing ages, got {actual_missing_age}"

    # Verify preserved missing payment_mode count
    assert actual_missing_payment == 114, (
        f"Expected 114 missing payment_mode values, got {actual_missing_payment}"
    )

    # Verify churned count and churn rate
    assert actual_churned == 514, f"Expected 514 churned subscribers, got {actual_churned}"
    assert actual_churn_rate == 21.42, f"Expected churn rate 21.42%, got {actual_churn_rate}%"

    return {
        "rows": actual_rows,
        "city_counts": actual_city_counts,
        "auto_renew_counts": actual_auto_renew_counts,
        "missing_age": actual_missing_age,
        "missing_payment_mode": actual_missing_payment,
        "churned_subscribers": actual_churned,
        "churn_rate_pct": actual_churn_rate,
    }


def build_report(df: pd.DataFrame, metrics: dict, validated: dict) -> str:
    """Build a detailed cleaning report from actual computed dataframe values."""
    lines = []
    lines.append("=" * 65)
    lines.append("SUBSCRIBER DATA CLEANING REPORT")
    lines.append("=" * 65)
    lines.append(f"Input file : {RAW_PATH}")
    lines.append(f"Output file: {CLEAN_PATH}")
    lines.append("")

    lines.append("1. DEDUPLICATION")
    lines.append("-" * 65)
    lines.append(f"Raw rows                 : {metrics['raw_rows']}")
    lines.append(f"Exact duplicates removed : {metrics['duplicate_rows_removed']}")
    lines.append(f"Cleaned rows             : {validated['rows']}")
    lines.append(f"Distinct subscriber IDs  : {df['subscriber_id'].nunique()}")
    lines.append("")

    lines.append("2. CITY STANDARDISATION")
    lines.append("-" * 65)
    lines.append(f"Raw distinct spellings   : {metrics['raw_city_variants']}")
    lines.append(f"Clean canonical values   : {df['city'].nunique()}")
    for city in CANONICAL_CITIES:
        lines.append(f"  {city:<12}: {validated['city_counts'].get(city, 0)}")
    lines.append("")

    lines.append("3. AUTO_RENEW STANDARDISATION")
    lines.append("-" * 65)
    lines.append(f"Raw distinct spellings   : {metrics['raw_auto_renew_variants']}")
    lines.append(f"Clean canonical values   : {df['auto_renew'].nunique()}")
    for val in ["No", "Yes"]:
        lines.append(f"  {val:<12}: {validated['auto_renew_counts'].get(val, 0)}")
    lines.append("")

    lines.append("4. AGE CLEANING (NUMERIC, NO IMPUTATION)")
    lines.append("-" * 65)
    lines.append(f"Column dtype after clean : {df['age'].dtype}")
    lines.append(f"Existing missing (dedup) : {metrics['existing_missing_age_after_dedup']}")
    lines.append(f"Out-of-range set to NaN  : {metrics['out_of_range_age_count']}")
    lines.append(f"Invalid ages replaced    : {metrics['out_of_range_age_values']}")
    lines.append(f"Total missing age values : {validated['missing_age']}")
    lines.append(f"Min / Max valid age      : {df['age'].min():.0f} / {df['age'].max():.0f}")
    lines.append("")

    lines.append("5. PAYMENT_MODE PRESERVATION (NO IMPUTATION)")
    lines.append("-" * 65)
    lines.append(f"Missing payment_mode     : {validated['missing_payment_mode']}")
    for mode, count in df["payment_mode"].value_counts(dropna=False).items():
        label = "<Missing (NaN)>" if pd.isna(mode) else str(mode)
        lines.append(f"  {label:<16}: {count}")
    lines.append("")

    lines.append("6. CHURN SUMMARY (CLEANED DATASET)")
    lines.append("-" * 65)
    lines.append(f"Churned subscribers      : {validated['churned_subscribers']}")
    lines.append(f"Retained subscribers     : {validated['rows'] - validated['churned_subscribers']}")
    lines.append(f"Churn rate               : {validated['churn_rate_pct']:.2f}%")
    lines.append("")

    lines.append("7. MISSING VALUES ACROSS ALL CLEANED COLUMNS")
    lines.append("-" * 65)
    missing_summary = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing %": ((df.isna().sum() / len(df)) * 100).round(2),
    })
    lines.append(missing_summary.to_string())
    lines.append("")

    lines.append("8. VALIDATION STATUS")
    lines.append("-" * 65)
    lines.append("All assignment reference assertions PASSED.")
    lines.append("=" * 65)
    return "\n".join(lines) + "\n"


def main():
    # Ensure raw input exists
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_PATH}")

    # Load raw subscribers data (original file is never modified)
    raw_df = pd.read_csv(RAW_PATH)

    # Clean the dataset
    clean_df, metrics = clean_subscribers(raw_df)

    # Validate cleaned dataframe against expected reference figures
    validated = validate_cleaned_data(clean_df)

    # Save cleaned dataset
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_PATH, index=False)

    # Generate and save the detailed cleaning report
    report_text = build_report(clean_df, metrics, validated)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    # Print report and output locations
    print(report_text)
    print(f"Cleaned dataset saved to: {CLEAN_PATH}")
    print(f"Cleaning report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
