"""build_churn_table.py -- Part B, Task 2: Feature engineering, 3-way stratified split, and leakage check.

Inputs (clean Part A outputs only; never raw CSVs):
- data/clean/subscribers.csv
- data/clean/recharges.csv

Outputs:
- outputs/churn_modelling_table.csv
- outputs/churn_split_manifest.json
- reports/churn_feature_split_leakage_report.txt

Does NOT train or save the final churn model or test_scores.csv.
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from features import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    OBSERVATION_CUTOFF,
    TARGET_COLUMN,
    WINDOW_START,
    build_modelling_table,
)


# Relative paths based on project root
CLEAN_SUBSCRIBERS_PATH = Path("data") / "clean" / "subscribers.csv"
CLEAN_RECHARGES_PATH = Path("data") / "clean" / "recharges.csv"

MODELLING_TABLE_PATH = Path("outputs") / "churn_modelling_table.csv"
SPLIT_MANIFEST_PATH = Path("outputs") / "churn_split_manifest.json"
REPORT_PATH = Path("reports") / "churn_feature_split_leakage_report.txt"


def create_stratified_splits(modelling_df: pd.DataFrame) -> dict[str, pd.Index]:
    """Perform the 60/20/20 three-way stratified split without any pre-split fitting."""
    y = modelling_df[TARGET_COLUMN]
    all_idx = modelling_df.index

    # First split: hold out 20% as test set
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    # Second split: split remaining 80% into 60% train and 20% validation (0.25 of 80%)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=y.loc[train_val_idx],
        random_state=42,
    )

    return {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx,
    }


def evaluate_random_forest(
    df: pd.DataFrame,
    splits: dict[str, pd.Index],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, float]:
    """Train RandomForestClassifier on training rows only and evaluate on validation rows."""
    feature_cols = numeric_cols + categorical_cols
    X_train = df.loc[splits["train"], feature_cols]
    y_train = df.loc[splits["train"], TARGET_COLUMN]
    X_val = df.loc[splits["validation"], feature_cols]
    y_val = df.loc[splits["validation"], TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    # Fit preprocessing + model strictly on training rows; test rows are never touched
    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)

    return {
        "accuracy": float(accuracy_score(y_val, val_preds)),
        "churn_f1": float(f1_score(y_val, val_preds, pos_label=1)),
    }


def validate_outputs(
    modelling_df: pd.DataFrame,
    splits: dict[str, pd.Index],
    leak_metrics: dict[str, float],
    clean_metrics: dict[str, float],
) -> dict:
    """Validate all Task 2 reference figures using explicit Python assertions."""
    assert len(modelling_df) == 2400, f"Expected 2400 rows, got {len(modelling_df)}"
    assert modelling_df[ID_COLUMN].nunique() == 2400, "Duplicate subscriber_id in modelling table"
    assert len(NUMERIC_FEATURES) == 12, f"Expected 12 numeric features, got {len(NUMERIC_FEATURES)}"
    assert len(CATEGORICAL_FEATURES) == 4, (
        f"Expected 4 categorical features, got {len(CATEGORICAL_FEATURES)}"
    )
    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in modelling_df.columns, f"Leakage column '{leak_col}' found in approved table"

    recency_missing = int(modelling_df["recency_days"].isna().sum())
    assert recency_missing == 76, f"Expected 76 missing recency_days, got {recency_missing}"

    train_ids = set(modelling_df.loc[splits["train"], ID_COLUMN])
    val_ids = set(modelling_df.loc[splits["validation"], ID_COLUMN])
    test_ids = set(modelling_df.loc[splits["test"], ID_COLUMN])

    assert len(train_ids & val_ids) == 0, "Overlap between train and validation splits"
    assert len(train_ids & test_ids) == 0, "Overlap between train and test splits"
    assert len(val_ids & test_ids) == 0, "Overlap between validation and test splits"
    assert len(train_ids | val_ids | test_ids) == 2400, "Splits do not cover all 2400 subscribers"

    split_summary = {}
    expected_splits = {
        "train": (1440, 308),
        "validation": (480, 103),
        "test": (480, 103),
    }
    for name, (exp_rows, exp_churn) in expected_splits.items():
        idx = splits[name]
        rows = len(idx)
        churners = int((modelling_df.loc[idx, TARGET_COLUMN] == 1).sum())
        assert rows == exp_rows, f"Split '{name}': expected {exp_rows} rows, got {rows}"
        assert churners == exp_churn, f"Split '{name}': expected {exp_churn} churners, got {churners}"
        split_summary[name] = {
            "rows": rows,
            "churners": churners,
            "retained": rows - churners,
            "churn_rate_pct": round((churners / rows) * 100, 2),
        }

    # Validate experiment metrics within tolerance +/- 0.03
    assert abs(leak_metrics["accuracy"] - 0.983) <= 0.03, (
        f"With-leakage accuracy {leak_metrics['accuracy']:.4f} outside 0.983 +/- 0.03"
    )
    assert abs(leak_metrics["churn_f1"] - 0.961) <= 0.03, (
        f"With-leakage churn F1 {leak_metrics['churn_f1']:.4f} outside 0.961 +/- 0.03"
    )
    assert abs(clean_metrics["accuracy"] - 0.82) <= 0.03, (
        f"Without-leakage accuracy {clean_metrics['accuracy']:.4f} outside 0.82 +/- 0.03"
    )
    assert abs(clean_metrics["churn_f1"] - 0.501) <= 0.03, (
        f"Without-leakage churn F1 {clean_metrics['churn_f1']:.4f} outside 0.501 +/- 0.03"
    )

    return split_summary


def build_report(
    feature_info: dict,
    modelling_df: pd.DataFrame,
    split_summary: dict,
    leak_metrics: dict[str, float],
    clean_metrics: dict[str, float],
) -> str:
    """Create a detailed report for feature engineering, splits, and leakage experiments."""
    lines = []
    lines.append("=" * 72)
    lines.append("PART B — TASK 2: MODELLING TABLE, STRATIFIED SPLIT & LEAKAGE REPORT")
    lines.append("=" * 72)
    lines.append(f"Subscribers input      : {CLEAN_SUBSCRIBERS_PATH}")
    lines.append(f"Recharges input        : {CLEAN_RECHARGES_PATH}")
    lines.append(f"Observation window     : {WINDOW_START.date()} to {OBSERVATION_CUTOFF.date()}")
    lines.append(f"Modelling table output : {MODELLING_TABLE_PATH}")
    lines.append(f"Split manifest output  : {SPLIT_MANIFEST_PATH}")
    lines.append("")

    lines.append("1. FEATURE ENGINEERING SUMMARY")
    lines.append("-" * 72)
    lines.append(f"Modelling rows                  : {feature_info['modelling_rows']:,}")
    lines.append(f"Numerical features ({len(NUMERIC_FEATURES)})         : {', '.join(NUMERIC_FEATURES)}")
    lines.append(f"Categorical features ({len(CATEGORICAL_FEATURES)})        : {', '.join(CATEGORICAL_FEATURES)}")
    lines.append(f"Recharges in window             : {feature_info['recharges_in_window']:,}")
    lines.append(f"Recharges after cutoff excluded : {feature_info['recharges_after_cutoff']}")
    lines.append(f"Missing recency_days            : {feature_info['recency_days_missing']}")
    lines.append(f"Missing age (preserved)         : {feature_info['age_missing']}")
    lines.append(f"Missing payment_mode (preserved): {feature_info['payment_mode_missing']}")
    lines.append(
        f"Target balance (churned=1/0)    : {feature_info['churned_count']} / {feature_info['retained_count']} "
        f"({(feature_info['churned_count'] / feature_info['modelling_rows']) * 100:.2f}% churn)"
    )
    lines.append("")

    lines.append("Engineered recharge feature summary (min / median / max):")
    for col in ("n_success_6m", "n_failed_6m", "recency_days"):
        s = modelling_df[col]
        lines.append(
            f"  {col:<14}: min={s.min():.0f}, median={s.median():.1f}, max={s.max():.0f}, missing={int(s.isna().sum())}"
        )
    lines.append("")

    lines.append("2. THREE-WAY STRATIFIED SPLIT (60% / 20% / 20%, random_state=42)")
    lines.append("-" * 72)
    for name in ("train", "validation", "test"):
        info = split_summary[name]
        lines.append(
            f"  {name:<10}: {info['rows']:>4} rows | {info['churners']:>3} churners ({info['churn_rate_pct']:.2f}%) | "
            f"{info['retained']:>4} retained"
        )
    lines.append("")

    lines.append("3. TARGET LEAKAGE EXPERIMENT (RandomForestClassifier, n_estimators=100, random_state=42)")
    lines.append("-" * 72)
    lines.append(f"Leakage columns tested in Experiment 1 : {', '.join(LEAKAGE_COLUMNS)}")
    lines.append(
        f"Experiment 1 (WITH leakage)    -> Validation Accuracy: {leak_metrics['accuracy']:.4f} "
        f"| Churn F1: {leak_metrics['churn_f1']:.4f}"
    )
    lines.append(
        f"Experiment 2 (WITHOUT leakage) -> Validation Accuracy: {clean_metrics['accuracy']:.4f} "
        f"| Churn F1: {clean_metrics['churn_f1']:.4f}"
    )
    lines.append(
        f"Inflation due to leakage       -> Accuracy: +{leak_metrics['accuracy'] - clean_metrics['accuracy']:.4f} "
        f"| Churn F1: +{leak_metrics['churn_f1'] - clean_metrics['churn_f1']:.4f}"
    )
    lines.append("")

    lines.append("4. VALIDATION STATUS")
    lines.append("-" * 72)
    lines.append("All Task 2 assertions PASSED (no test rows touched during preprocessing or fitting).")
    lines.append("=" * 72)
    return "\n".join(lines) + "\n"


def main():
    for path in (CLEAN_SUBSCRIBERS_PATH, CLEAN_RECHARGES_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required clean CSV not found: {path}")

    subscribers_df = pd.read_csv(CLEAN_SUBSCRIBERS_PATH)
    recharges_df = pd.read_csv(CLEAN_RECHARGES_PATH)

    # Part A: Build approved modelling table
    modelling_df, feature_info = build_modelling_table(subscribers_df, recharges_df)

    # Part B: Three-way stratified split
    splits = create_stratified_splits(modelling_df)

    # Part C: Leakage vs. non-leakage experiments on train/validation only
    # Experiment 1 attaches leakage columns strictly in memory for the comparison
    leak_df = modelling_df.merge(
        subscribers_df[[ID_COLUMN] + LEAKAGE_COLUMNS], on=ID_COLUMN, how="left"
    )
    leak_metrics = evaluate_random_forest(
        leak_df,
        splits,
        numeric_cols=NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        categorical_cols=CATEGORICAL_FEATURES + ["closure_request_logged"],
    )
    clean_metrics = evaluate_random_forest(
        modelling_df,
        splits,
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
    )

    # Validate all expectations before/alongside saving artifacts
    split_summary = validate_outputs(modelling_df, splits, leak_metrics, clean_metrics)

    # Save approved modelling table (without leakage columns)
    MODELLING_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    modelling_df.to_csv(MODELLING_TABLE_PATH, index=False)

    # Save split manifest with subscriber IDs for downstream Part B tasks
    manifest = {
        "random_state": 42,
        "split_strategy": "stratified_60_20_20 (test_size=0.20, then test_size=0.25)",
        "observation_cutoff": str(OBSERVATION_CUTOFF.date()),
        "id_column": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "counts": split_summary,
        "splits": {
            name: modelling_df.loc[idx, ID_COLUMN].tolist()
            for name, idx in splits.items()
        },
    }
    SPLIT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Save report
    report_text = build_report(feature_info, modelling_df, split_summary, leak_metrics, clean_metrics)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)


if __name__ == "__main__":
    main()
