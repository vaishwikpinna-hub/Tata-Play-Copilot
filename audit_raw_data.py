
import pandas as pd
from pathlib import Path

# Project folder and raw data location
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

# Load the original CSV files
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")

# Store the audit report
report = []


def add(text=""):
    report.append(str(text))


def audit_dataset(df, name):
    add("=" * 65)
    add(f"RAW DATA AUDIT: {name}")
    add("=" * 65)

    # Dataset shape
    add(f"Shape: {df.shape}")
    add(f"Rows: {df.shape[0]}")
    add(f"Columns: {df.shape[1]}")

    # Data types
    add("\nDATA TYPES:")
    add(df.dtypes.to_string())

    # Missing values
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100

    missing_report = pd.DataFrame({
        "Missing Count": missing_count,
        "Missing Percentage": missing_percent.round(2)
    })

    add("\nMISSING VALUE REPORT:")
    add(missing_report.to_string())

    add("\n")


# Audit both datasets
audit_dataset(subscribers, "subscribers.csv")
audit_dataset(recharges, "recharges.csv")


# Additional data-quality checks
add("=" * 65)
add("DATA QUALITY CHECKS")
add("=" * 65)

# Subscribers checks
add("\nSUBSCRIBERS:")

add(f"Exact duplicate rows: {subscribers.duplicated().sum()}")

add(
    f"Distinct subscriber IDs: "
    f"{subscribers['subscriber_id'].nunique()}"
)

age = pd.to_numeric(subscribers["age"], errors="coerce")

invalid_age = age.notna() & ~age.between(10, 100)

add(f"Blank age values: {subscribers['age'].isna().sum()}")
add(f"Age values outside 10-100: {invalid_age.sum()}")

add(
    f"Blank payment_mode values: "
    f"{subscribers['payment_mode'].isna().sum()}"
)

add(
    f"Distinct raw city spellings: "
    f"{subscribers['city'].nunique()}"
)

add(
    f"Distinct raw auto_renew spellings: "
    f"{subscribers['auto_renew'].nunique()}"
)

add(
    f"Blank next_cycle_recharge_inr values: "
    f"{subscribers['next_cycle_recharge_inr'].isna().sum()}"
)


# Recharges checks
add("\nRECHARGES:")

add(f"Exact duplicate rows: {recharges.duplicated().sum()}")

add(
    f"Distinct recharge IDs: "
    f"{recharges['recharge_id'].nunique()}"
)

amount_text = recharges["amount_inr"].astype("string").str.strip()

plain_number = amount_text.str.fullmatch(
    r"\d+(?:\.\d+)?",
    na=False
)

add(
    f"Amount values that are not plain numbers: "
    f"{(~plain_number).sum()}"
)

add(
    f"Distinct raw status spellings: "
    f"{recharges['status'].nunique()}"
)

valid_subscriber_ids = set(subscribers["subscriber_id"].dropna())

orphan_rows = ~recharges["subscriber_id"].isin(valid_subscriber_ids)

add(
    f"Recharge rows with unknown subscriber IDs: "
    f"{orphan_rows.sum()}"
)


# Display and save report
final_report = "\n".join(report)

print(final_report)

report_dir = BASE_DIR / "reports"
report_dir.mkdir(exist_ok=True)

report_path = report_dir / "raw_data_audit.txt"
report_path.write_text(final_report, encoding="utf-8")

print(f"\nAudit report saved to: {report_path}")
