"""train_evaluate_tune.py -- Part B, Tasks 3, 4, and 5:
- Task 3: Preprocess without leakage
- Task 4: Baseline, simple models, and overfitting (including depth sweep 1..10)
- Task 5: Tune Logistic Regression and Random Forest with 5-fold StratifiedKFold CV

Reuses outputs/churn_modelling_table.csv and outputs/churn_split_manifest.json
from Task 2. Never fits on validation or test rows, and never evaluates on test rows.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# Relative paths based on project root
MODELLING_TABLE_PATH = Path("outputs") / "churn_modelling_table.csv"
SPLIT_MANIFEST_PATH = Path("outputs") / "churn_split_manifest.json"

PREPROC_REPORT_PATH = Path("reports") / "churn_preprocessing_report.txt"
BASELINE_REPORT_PATH = Path("reports") / "churn_baseline_overfitting_report.txt"
TUNING_REPORT_PATH = Path("reports") / "churn_tuning_report.txt"

BASELINE_METRICS_CSV = Path("outputs") / "baseline_validation_metrics.csv"
DEPTH_SWEEP_CSV = Path("outputs") / "decision_tree_depth_sweep.csv"
LOGISTIC_CV_CSV = Path("outputs") / "logistic_cv_results.csv"
RF_CV_CSV = Path("outputs") / "random_forest_cv_results.csv"

LEAKAGE_COLUMNS = ("closure_request_logged", "next_cycle_recharge_inr")


def load_modelling_inputs() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """Load approved modelling table and split manifest; return train and validation splits."""
    for path in (MODELLING_TABLE_PATH, SPLIT_MANIFEST_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required Task 2 output not found: {path}")

    modelling_df = pd.read_csv(MODELLING_TABLE_PATH)
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))

    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in modelling_df.columns, f"Leakage column '{leak_col}' present"

    train_ids = manifest["splits"]["train"]
    val_ids = manifest["splits"]["validation"]
    test_ids = manifest["splits"]["test"]

    assert set(train_ids).isdisjoint(test_ids), "Train and test splits overlap"
    assert set(val_ids).isdisjoint(test_ids), "Validation and test splits overlap"
    assert set(train_ids).isdisjoint(val_ids), "Train and validation splits overlap"
    assert len(train_ids) == 1440 and len(val_ids) == 480 and len(test_ids) == 480

    # Slice strictly train and validation rows in exact manifest order; test rows remain untouched
    indexed = modelling_df.set_index("subscriber_id")
    train_df = indexed.loc[train_ids].reset_index()
    val_df = indexed.loc[val_ids].reset_index()
    return modelling_df, manifest, train_df, val_df


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create the leak-free ColumnTransformer for numerical and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def run_task3_preprocessing(
    modelling_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[ColumnTransformer, dict]:
    """Task 3: Fit preprocessing on training rows only and verify statistics."""
    feature_cols = numeric_features + categorical_features
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # Fit ONLY on training data; transform validation data without refitting
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_val_transformed = preprocessor.transform(X_val)

    output_cols = int(X_train_transformed.shape[1])
    age_idx = numeric_features.index("age")
    tenure_idx = numeric_features.index("tenure_months")

    learned_median_age = float(
        preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    )
    train_tenure_mean = float(
        preprocessor.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
    )
    full_tenure_mean = float(modelling_df["tenure_months"].mean())

    train_nans = int(np.isnan(X_train_transformed).sum())
    val_nans = int(np.isnan(X_val_transformed).sum())
    feature_names_out = preprocessor.get_feature_names_out().tolist()

    # Validate Task 3 expectations
    assert output_cols == 31, f"Expected 31 output features, got {output_cols}"
    assert learned_median_age == 38.0, f"Expected median age 38.0, got {learned_median_age}"
    assert abs(train_tenure_mean - 22.65) <= 0.01, (
        f"Expected train tenure mean ~22.65, got {train_tenure_mean:.4f}"
    )
    assert abs(full_tenure_mean - 22.46) <= 0.01, (
        f"Expected full tenure mean ~22.46, got {full_tenure_mean:.4f}"
    )
    assert train_nans == 0 and val_nans == 0, (
        f"Missing values remain after transformation: train={train_nans}, val={val_nans}"
    )

    stats = {
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "raw_numeric_count": len(numeric_features),
        "raw_categorical_count": len(categorical_features),
        "output_columns": output_cols,
        "learned_median_age": learned_median_age,
        "train_tenure_mean": train_tenure_mean,
        "full_tenure_mean": full_tenure_mean,
        "train_nans_after": train_nans,
        "val_nans_after": val_nans,
        "feature_names_out": feature_names_out,
    }
    return preprocessor, stats


def run_task4_baselines_and_overfitting(
    preprocessor: ColumnTransformer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 4: Evaluate majority baseline, Logistic Regression, Decision Tree, RF, and depth sweep."""
    X_train, y_train = train_df[feature_cols], train_df["churned"]
    X_val, y_val = val_df[feature_cols], val_df["churned"]

    baseline_rows = []

    # Model 1: Majority-class baseline (always predict retained = 0)
    maj_train_pred = np.zeros(len(y_train), dtype=int)
    maj_val_pred = np.zeros(len(y_val), dtype=int)
    baseline_rows.append({
        "model": "Majority-Class Baseline (always 0)",
        "train_accuracy": float(accuracy_score(y_train, maj_train_pred)),
        "val_accuracy": float(accuracy_score(y_val, maj_val_pred)),
        "val_precision": float(precision_score(y_val, maj_val_pred, zero_division=0)),
        "val_recall": float(recall_score(y_val, maj_val_pred, zero_division=0)),
        "val_churn_f1": float(f1_score(y_val, maj_val_pred, pos_label=1, zero_division=0)),
    })

    # Models 2, 3, 4 inside preprocessing Pipelines fit strictly on training rows
    model_specs = [
        ("Logistic Regression (max_iter=1000)", LogisticRegression(max_iter=1000)),
        ("Unrestricted Decision Tree (random_state=42)", DecisionTreeClassifier(random_state=42)),
        ("Default Random Forest (n_estimators=100, random_state=42)", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
    for name, estimator in model_specs:
        pipe = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)
        baseline_rows.append({
            "model": name,
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "val_accuracy": float(accuracy_score(y_val, val_pred)),
            "val_precision": float(precision_score(y_val, val_pred, zero_division=0)),
            "val_recall": float(recall_score(y_val, val_pred, zero_division=0)),
            "val_churn_f1": float(f1_score(y_val, val_pred, pos_label=1, zero_division=0)),
        })

    baseline_df = pd.DataFrame(baseline_rows)

    # Validate Task 4 reference metrics
    m1 = baseline_df.iloc[0]
    assert abs(m1["val_accuracy"] - 0.785) <= 0.005, f"M1 acc {m1['val_accuracy']:.4f}"
    assert m1["val_churn_f1"] == 0.0, f"M1 F1 {m1['val_churn_f1']:.4f}"

    m2 = baseline_df.iloc[1]
    assert abs(m2["val_accuracy"] - 0.833) <= 0.03, f"M2 acc {m2['val_accuracy']:.4f}"
    assert abs(m2["val_precision"] - 0.646) <= 0.03, f"M2 prec {m2['val_precision']:.4f}"
    assert abs(m2["val_recall"] - 0.495) <= 0.03, f"M2 rec {m2['val_recall']:.4f}"
    assert abs(m2["val_churn_f1"] - 0.560) <= 0.03, f"M2 F1 {m2['val_churn_f1']:.4f}"

    m3 = baseline_df.iloc[2]
    m4 = baseline_df.iloc[3]
    assert m3["train_accuracy"] == 1.0, f"M3 train acc {m3['train_accuracy']:.4f}"
    assert m4["train_accuracy"] == 1.0, f"M4 train acc {m4['train_accuracy']:.4f}"
    assert abs(m3["val_churn_f1"] - 0.46) <= 0.03, f"M3 val F1 {m3['val_churn_f1']:.4f}"
    assert abs(m4["val_churn_f1"] - 0.51) <= 0.03, f"M4 val F1 {m4['val_churn_f1']:.4f}"

    # Decision Tree depth sweep (max_depth = 1..10)
    sweep_rows = []
    for depth in range(1, 11):
        dt_pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", DecisionTreeClassifier(max_depth=depth, random_state=42)),
            ]
        )
        dt_pipe.fit(X_train, y_train)
        tr_acc = float(accuracy_score(y_train, dt_pipe.predict(X_train)))
        va_pred = dt_pipe.predict(X_val)
        va_acc = float(accuracy_score(y_val, va_pred))
        va_f1 = float(f1_score(y_val, va_pred, pos_label=1, zero_division=0))
        sweep_rows.append({
            "max_depth": depth,
            "train_accuracy": tr_acc,
            "val_accuracy": va_acc,
            "val_churn_f1": va_f1,
        })

    sweep_df = pd.DataFrame(sweep_rows)
    best_depth = int(sweep_df.loc[sweep_df["val_churn_f1"].idxmax(), "max_depth"])
    assert best_depth in (5, 6, 7), f"Expected best depth in (5, 6, 7), got {best_depth}"
    assert abs(sweep_df.loc[sweep_df["max_depth"] == 1, "train_accuracy"].iloc[0] - 0.815) <= 0.03
    assert abs(sweep_df.loc[sweep_df["max_depth"] == 10, "train_accuracy"].iloc[0] - 0.957) <= 0.03
    assert abs(sweep_df.loc[sweep_df["max_depth"] == best_depth, "val_churn_f1"].iloc[0] - 0.545) <= 0.03
    assert abs(sweep_df.loc[sweep_df["max_depth"] == 10, "val_churn_f1"].iloc[0] - 0.44) <= 0.03

    return baseline_df, sweep_df


def run_task5_tuning(
    preprocessor: ColumnTransformer,
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Task 5: 5-fold StratifiedKFold GridSearchCV tuning on training rows ONLY."""
    X_train, y_train = train_df[feature_cols], train_df["churned"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Logistic Regression grid search
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_grid = GridSearchCV(
        estimator=lr_pipe,
        param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)

    lr_results_df = pd.DataFrame({
        "C": [p["classifier__C"] for p in lr_grid.cv_results_["params"]],
        "mean_cv_f1": lr_grid.cv_results_["mean_test_score"],
        "std_cv_f1": lr_grid.cv_results_["std_test_score"],
        "rank_test_score": lr_grid.cv_results_["rank_test_score"],
    }).sort_values("C").reset_index(drop=True)

    lr_best_c = lr_grid.best_params_["classifier__C"]
    lr_best_mean = float(lr_grid.best_score_)
    lr_best_std = float(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_])

    assert len(lr_results_df) == 5, f"Expected 5 LR combinations, got {len(lr_results_df)}"
    assert lr_best_c == 100, f"Expected best C=100, got {lr_best_c}"
    assert abs(lr_best_mean - 0.507) <= 0.03, f"Expected LR mean CV F1 ~0.507, got {lr_best_mean:.4f}"
    assert abs(lr_best_std - 0.035) <= 0.03, f"Expected LR std ~0.035, got {lr_best_std:.4f}"
    for _, row in lr_results_df[lr_results_df["C"] >= 0.1].iterrows():
        assert abs(float(row["mean_cv_f1"]) - lr_best_mean) <= 0.01, (
            f"C={row['C']} F1 {row['mean_cv_f1']:.4f} not within 0.01 of best {lr_best_mean:.4f}"
        )

    # 2. Random Forest grid search (45 combinations x 5 folds = 225 fits)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(random_state=42)),
        ]
    )
    rf_param_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    }
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid=rf_param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    rf_results_df = pd.DataFrame({
        "n_estimators": [p["classifier__n_estimators"] for p in rf_grid.cv_results_["params"]],
        "max_depth": [p["classifier__max_depth"] for p in rf_grid.cv_results_["params"]],
        "max_features": [p["classifier__max_features"] for p in rf_grid.cv_results_["params"]],
        "mean_cv_f1": rf_grid.cv_results_["mean_test_score"],
        "std_cv_f1": rf_grid.cv_results_["std_test_score"],
        "rank_test_score": rf_grid.cv_results_["rank_test_score"],
    }).sort_values(["rank_test_score", "n_estimators", "max_depth", "max_features"]).reset_index(drop=True)

    rf_best_params = {
        "n_estimators": int(rf_grid.best_params_["classifier__n_estimators"]),
        "max_depth": int(rf_grid.best_params_["classifier__max_depth"]),
        "max_features": int(rf_grid.best_params_["classifier__max_features"]),
    }
    rf_best_mean = float(rf_grid.best_score_)
    rf_best_std = float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_])

    assert len(rf_results_df) == 45, f"Expected 45 RF combinations, got {len(rf_results_df)}"
    assert rf_grid.n_splits_ == 5, f"Expected 5 CV folds, got {rf_grid.n_splits_}"
    total_rf_fits = len(rf_results_df) * rf_grid.n_splits_
    assert total_rf_fits == 225, f"Expected 225 RF fits, got {total_rf_fits}"
    assert abs(rf_best_mean - 0.434) <= 0.03, f"Expected RF mean CV F1 ~0.434, got {rf_best_mean:.4f}"
    assert abs(rf_best_std - 0.060) <= 0.03, f"Expected RF std ~0.060, got {rf_best_std:.4f}"

    summary = {
        "cv_folds": int(rf_grid.n_splits_),
        "lr_combinations": len(lr_results_df),
        "lr_total_fits": len(lr_results_df) * int(lr_grid.n_splits_),
        "lr_best_c": lr_best_c,
        "lr_best_mean_f1": lr_best_mean,
        "lr_best_std_f1": lr_best_std,
        "rf_combinations": len(rf_results_df),
        "rf_total_fits": total_rf_fits,
        "rf_best_params": rf_best_params,
        "rf_best_mean_f1": rf_best_mean,
        "rf_best_std_f1": rf_best_std,
    }
    return lr_results_df, rf_results_df, summary


def write_reports(
    stats: dict,
    baseline_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    lr_results_df: pd.DataFrame,
    rf_results_df: pd.DataFrame,
    tuning_summary: dict,
) -> None:
    """Write the three required Part B reports from calculated results."""
    for path in (PREPROC_REPORT_PATH, BASELINE_REPORT_PATH, TUNING_REPORT_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Preprocessing report
    preproc_lines = [
        "=" * 72,
        "PART B — TASK 3: PREPROCESSING WITHOUT LEAKAGE REPORT",
        "=" * 72,
        f"Training rows fitted          : {stats['train_rows']}",
        f"Validation rows transformed   : {stats['val_rows']} (never fitted)",
        "Test rows                     : Not touched in Task 3",
        f"Input numerical features      : {stats['raw_numeric_count']}",
        f"Input categorical features    : {stats['raw_categorical_count']}",
        f"Output transformed columns    : {stats['output_columns']}",
        f"Learned median age (train)    : {stats['learned_median_age']:.1f}",
        f"Train scaler mean tenure_months: {stats['train_tenure_mean']:.4f}",
        f"Full-data mean tenure_months   : {stats['full_tenure_mean']:.4f}",
        f"Difference (train - full)      : {stats['train_tenure_mean'] - stats['full_tenure_mean']:+.4f}",
        f"Missing values after transform : train={stats['train_nans_after']}, validation={stats['val_nans_after']}",
        "",
        "Transformed feature names (31):",
    ]
    preproc_lines.extend(f"  {i:2d}. {name}" for i, name in enumerate(stats["feature_names_out"], start=1))
    preproc_lines.append("=" * 72)
    PREPROC_REPORT_PATH.write_text("\n".join(preproc_lines) + "\n", encoding="utf-8")

    # 2. Baseline & overfitting report
    best_row = sweep_df.loc[sweep_df["val_churn_f1"].idxmax()]
    base_lines = [
        "=" * 72,
        "PART B — TASK 4: BASELINE, SIMPLE MODELS & OVERFITTING REPORT",
        "=" * 72,
        "VALIDATION METRICS (Baseline and Simple Models):",
        baseline_df.round(4).to_string(index=False),
        "",
        "DECISION TREE DEPTH SWEEP (max_depth = 1..10):",
        sweep_df.round(4).to_string(index=False),
        "",
        f"Best validation Churn F1 depth : max_depth={int(best_row['max_depth'])} "
        f"(train_acc={best_row['train_accuracy']:.4f}, val_churn_f1={best_row['val_churn_f1']:.4f})",
        f"Depth 10 overfitting gap       : train_acc={sweep_df.iloc[-1]['train_accuracy']:.4f} "
        f"vs val_churn_f1={sweep_df.iloc[-1]['val_churn_f1']:.4f}",
        "=" * 72,
    ]
    BASELINE_REPORT_PATH.write_text("\n".join(base_lines) + "\n", encoding="utf-8")

    # 3. Tuning report
    more_consistent = (
        "Logistic Regression"
        if tuning_summary["lr_best_std_f1"] < tuning_summary["rf_best_std_f1"]
        else "Random Forest"
    )
    tune_lines = [
        "=" * 72,
        "PART B — TASK 5: CROSS-VALIDATION HYPERPARAMETER TUNING REPORT",
        "=" * 72,
        "CV Configuration: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring='f1'",
        "Scope           : Training rows ONLY (1,440 rows); validation & test untouched.",
        "",
        "1. LOGISTIC REGRESSION GRID SEARCH",
        "-" * 72,
        lr_results_df.round(4).to_string(index=False),
        "",
        f"Best C                : {tuning_summary['lr_best_c']}",
        f"Best mean CV F1       : {tuning_summary['lr_best_mean_f1']:.4f}",
        f"Best CV F1 std dev    : {tuning_summary['lr_best_std_f1']:.4f}",
        "",
        "2. RANDOM FOREST GRID SEARCH (45 combinations x 5 folds = 225 fits)",
        "-" * 72,
        rf_results_df.round(4).to_string(index=False),
        "",
        f"Total combinations    : {tuning_summary['rf_combinations']}",
        f"Total CV fits         : {tuning_summary['rf_total_fits']}",
        f"Best parameters       : {tuning_summary['rf_best_params']}",
        f"Best mean CV F1       : {tuning_summary['rf_best_mean_f1']:.4f}",
        f"Best CV F1 std dev    : {tuning_summary['rf_best_std_f1']:.4f}",
        "",
        "3. MODEL CONSISTENCY COMPARISON",
        "-" * 72,
        f"Logistic Regression best CV std : {tuning_summary['lr_best_std_f1']:.4f}",
        f"Random Forest best CV std       : {tuning_summary['rf_best_std_f1']:.4f}",
        f"More consistent across folds    : {more_consistent}",
        "=" * 72,
    ]
    TUNING_REPORT_PATH.write_text("\n".join(tune_lines) + "\n", encoding="utf-8")


def main():
    modelling_df, manifest, train_df, val_df = load_modelling_inputs()
    numeric_features = manifest["numeric_features"]
    categorical_features = manifest["categorical_features"]
    feature_cols = numeric_features + categorical_features

    # Task 3: Preprocessing without leakage
    preprocessor, preproc_stats = run_task3_preprocessing(
        modelling_df, train_df, val_df, numeric_features, categorical_features
    )

    # Task 4: Baselines, simple models, and Decision Tree depth sweep
    baseline_df, sweep_df = run_task4_baselines_and_overfitting(
        preprocessor, train_df, val_df, feature_cols
    )

    # Task 5: 5-fold CV GridSearchCV on training rows only
    lr_results_df, rf_results_df, tuning_summary = run_task5_tuning(
        preprocessor, train_df, feature_cols
    )

    # Save supporting CSV outputs
    BASELINE_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    baseline_df.to_csv(BASELINE_METRICS_CSV, index=False)
    sweep_df.to_csv(DEPTH_SWEEP_CSV, index=False)
    lr_results_df.to_csv(LOGISTIC_CV_CSV, index=False)
    rf_results_df.to_csv(RF_CV_CSV, index=False)

    # Save text reports
    write_reports(preproc_stats, baseline_df, sweep_df, lr_results_df, rf_results_df, tuning_summary)

    # Print clear summary
    print(PREPROC_REPORT_PATH.read_text(encoding="utf-8"))
    print(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    print(TUNING_REPORT_PATH.read_text(encoding="utf-8"))
    print("All Tasks 3, 4, and 5 assertions PASSED.")


if __name__ == "__main__":
    main()
