"""threshold_cost_analysis.py -- Part B, Tasks 6 and 7:
- Task 6: Threshold search (0.10 to 0.90, step 0.05) on validation data using
  business cost (FN * 1200 + FP * 300), model + threshold selection on validation
  cost only, and single final evaluation on the untouched test set.
- Task 7: Interpretability (Random Forest top-5 feature importances and Logistic
  Regression coefficient interpretations), Joblib model persistence + reload
  verification, test_scores.csv export, model_metadata.json, and reports.

Reuses Task 2's modelling table and split manifest and Task 5's tuned
hyperparameters. Does not modify raw/clean data or touch test rows before final
model and threshold selection.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Relative paths based on project root
MODELLING_TABLE_PATH = Path("outputs") / "churn_modelling_table.csv"
SPLIT_MANIFEST_PATH = Path("outputs") / "churn_split_manifest.json"
LOGISTIC_CV_PATH = Path("outputs") / "logistic_cv_results.csv"
RF_CV_PATH = Path("outputs") / "random_forest_cv_results.csv"

MODEL_PATH = Path("outputs") / "churn_model.joblib"
TEST_SCORES_PATH = Path("outputs") / "test_scores.csv"
THRESHOLD_SEARCH_PATH = Path("outputs") / "threshold_search_results.csv"
MODEL_METADATA_PATH = Path("outputs") / "model_metadata.json"

THRESHOLD_REPORT_PATH = Path("reports") / "churn_threshold_cost_report.txt"
FINAL_REPORT_PATH = Path("reports") / "churn_final_evaluation_report.txt"

FN_COST_INR = 1200
FP_COST_INR = 300
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]
LEAKAGE_COLUMNS = ("closure_request_logged", "next_cycle_recharge_inr")


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create the leak-free ColumnTransformer matching Task 3."""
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


def compute_classification_metrics(
    y_true: pd.Series, y_prob: np.ndarray, threshold: float
) -> dict:
    """Compute confusion matrix counts, precision, recall, F1, accuracy, and business cost."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    business_cost = int(fn) * FN_COST_INR + int(fp) * FP_COST_INR
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "business_cost_inr": business_cost,
    }


def load_inputs_and_best_params() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, float, dict]:
    """Load Task 2 splits/table and Task 5 winning hyperparameters."""
    for path in (MODELLING_TABLE_PATH, SPLIT_MANIFEST_PATH, LOGISTIC_CV_PATH, RF_CV_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input from Tasks 2/5 not found: {path}")

    modelling_df = pd.read_csv(MODELLING_TABLE_PATH)
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))

    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in modelling_df.columns, f"Leakage column '{leak_col}' present"

    train_ids = manifest["splits"]["train"]
    val_ids = manifest["splits"]["validation"]
    test_ids = manifest["splits"]["test"]

    assert len(train_ids) == 1440 and len(val_ids) == 480 and len(test_ids) == 480
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    indexed = modelling_df.set_index("subscriber_id")
    train_df = indexed.loc[train_ids].reset_index()
    val_df = indexed.loc[val_ids].reset_index()
    test_df = indexed.loc[test_ids].reset_index()

    lr_cv = pd.read_csv(LOGISTIC_CV_PATH).sort_values("rank_test_score")
    rf_cv = pd.read_csv(RF_CV_PATH).sort_values("rank_test_score")

    best_lr_c = float(lr_cv.iloc[0]["C"])
    best_rf_row = rf_cv.iloc[0]
    best_rf_params = {
        "n_estimators": int(best_rf_row["n_estimators"]),
        "max_depth": int(best_rf_row["max_depth"]),
        "max_features": int(best_rf_row["max_features"]),
        "random_state": 42,
    }

    return manifest, train_df, val_df, test_df, best_lr_c, best_rf_params


def interpret_models(
    lr_pipeline: Pipeline, rf_pipeline: Pipeline
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Extract RF top-5 feature importances and LR coefficients with domain interpretations."""
    rf_feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    rf_importances = rf_pipeline.named_steps["classifier"].feature_importances_
    rf_imp_df = (
        pd.DataFrame({"feature": rf_feature_names, "importance": rf_importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    lr_feature_names = lr_pipeline.named_steps["preprocessor"].get_feature_names_out()
    lr_coefs = lr_pipeline.named_steps["classifier"].coef_[0]
    lr_coef_df = (
        pd.DataFrame(
            {
                "feature": lr_feature_names,
                "coefficient": lr_coefs,
                "odds_ratio": np.exp(lr_coefs),
                "abs_coefficient": np.abs(lr_coefs),
            }
        )
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )

    coef_lookup = lr_coef_df.set_index("feature").to_dict(orient="index")
    lr_interpretations = [
        {
            "feature": "cat__auto_renew_Yes",
            "coefficient": float(coef_lookup["cat__auto_renew_Yes"]["coefficient"]),
            "odds_ratio": float(coef_lookup["cat__auto_renew_Yes"]["odds_ratio"]),
            "interpretation": (
                "Enabling auto-renew strongly reduces churn odds (negative coefficient): "
                "subscribers on automatic payments avoid manual-renewal drop-offs."
            ),
        },
        {
            "feature": "num__support_calls_90d",
            "coefficient": float(coef_lookup["num__support_calls_90d"]["coefficient"]),
            "odds_ratio": float(coef_lookup["num__support_calls_90d"]["odds_ratio"]),
            "interpretation": (
                "Each +1 standard-deviation increase in 90-day support calls sharply raises "
                "churn log-odds (positive coefficient), signalling unresolved service or billing friction."
            ),
        },
        {
            "feature": "num__tenure_months",
            "coefficient": float(coef_lookup["num__tenure_months"]["coefficient"]),
            "odds_ratio": float(coef_lookup["num__tenure_months"]["odds_ratio"]),
            "interpretation": (
                "Longer subscriber tenure reduces churn log-odds (negative coefficient): "
                "established customers are substantially more sticky than newer subscribers."
            ),
        },
        {
            "feature": "num__recency_days",
            "coefficient": float(coef_lookup["num__recency_days"]["coefficient"]),
            "odds_ratio": float(coef_lookup["num__recency_days"]["odds_ratio"]),
            "interpretation": (
                "More days elapsed since the last successful recharge increases churn log-odds "
                "(positive coefficient), reflecting payment disengagement."
            ),
        },
        {
            "feature": "num__n_failed_6m",
            "coefficient": float(coef_lookup["num__n_failed_6m"]["coefficient"]),
            "odds_ratio": float(coef_lookup["num__n_failed_6m"]["odds_ratio"]),
            "interpretation": (
                "More failed recharge attempts in the past 6 months raise churn log-odds "
                "(positive coefficient), reflecting payment friction that often precedes churn."
            ),
        },
    ]

    return rf_imp_df, lr_coef_df, lr_interpretations


def main():
    manifest, train_df, val_df, test_df, best_lr_c, best_rf_params = load_inputs_and_best_params()
    numeric_features = manifest["numeric_features"]
    categorical_features = manifest["categorical_features"]
    feature_cols = numeric_features + categorical_features

    X_train, y_train = train_df[feature_cols], train_df["churned"]
    X_val, y_val = val_df[feature_cols], val_df["churned"]
    X_test, y_test = test_df[feature_cols], test_df["churned"]

    # Fit the two Task 5 tuned candidate pipelines strictly on training rows
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("classifier", LogisticRegression(C=best_lr_c, max_iter=1000)),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("classifier", RandomForestClassifier(**best_rf_params)),
        ]
    )

    lr_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    candidates = {
        "Tuned Logistic Regression": {
            "pipeline": lr_pipeline,
            "params": {"C": best_lr_c, "max_iter": 1000},
        },
        "Tuned Random Forest": {
            "pipeline": rf_pipeline,
            "params": best_rf_params,
        },
    }

    # Task 6: Search thresholds 0.10..0.90 (step 0.05) on VALIDATION DATA ONLY
    search_rows = []
    for model_name, info in candidates.items():
        val_probs = info["pipeline"].predict_proba(X_val)[:, 1]
        for threshold in THRESHOLDS:
            metrics = compute_classification_metrics(y_val, val_probs, threshold)
            search_rows.append({"model": model_name, **metrics})

    search_df = pd.DataFrame(search_rows)
    assert len(search_df) == len(candidates) * len(THRESHOLDS) == 34

    # Select final model and threshold using lowest validation business cost ONLY
    best_row = search_df.sort_values(
        by=["business_cost_inr", "f1", "threshold"], ascending=[True, False, True]
    ).iloc[0]
    selected_model_name = str(best_row["model"])
    selected_threshold = float(best_row["threshold"])
    selected_pipeline = candidates[selected_model_name]["pipeline"]
    selected_params = candidates[selected_model_name]["params"]

    # Save threshold search results CSV
    THRESHOLD_SEARCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    search_df.to_csv(THRESHOLD_SEARCH_PATH, index=False)

    # Task 7: Save selected fitted pipeline with Joblib, reload, and verify identical predictions
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, MODEL_PATH)
    reloaded_pipeline = joblib.load(MODEL_PATH)

    # Evaluate on the untouched test set EXACTLY ONCE after model + threshold selection
    test_probs_orig = selected_pipeline.predict_proba(X_test)[:, 1]
    test_probs_reloaded = reloaded_pipeline.predict_proba(X_test)[:, 1]
    assert np.array_equal(test_probs_orig, test_probs_reloaded), (
        "Reloaded Joblib pipeline probabilities differ from original pipeline!"
    )
    assert np.array_equal(
        (test_probs_orig >= selected_threshold).astype(int),
        (test_probs_reloaded >= selected_threshold).astype(int),
    ), "Reloaded Joblib pipeline class predictions differ from original pipeline!"

    test_metrics_selected = compute_classification_metrics(y_test, test_probs_reloaded, selected_threshold)
    test_metrics_default = compute_classification_metrics(y_test, test_probs_reloaded, 0.50)

    # Generate outputs/test_scores.csv (480 rows: subscriber_id, churn_probability, churned)
    test_scores_df = pd.DataFrame(
        {
            "subscriber_id": test_df["subscriber_id"],
            "churn_probability": np.round(test_probs_reloaded, 6),
            "churned": y_test.astype(int),
        }
    )
    assert len(test_scores_df) == 480, f"Expected 480 rows in test_scores.csv, got {len(test_scores_df)}"
    assert list(test_scores_df.columns) == ["subscriber_id", "churn_probability", "churned"]
    assert test_scores_df["churn_probability"].between(0.0, 1.0).all()
    assert int((test_scores_df["churned"] == 1).sum()) == 103
    test_scores_df.to_csv(TEST_SCORES_PATH, index=False)

    # Extract Task 7 model interpretability insights
    rf_imp_df, lr_coef_df, lr_interpretations = interpret_models(lr_pipeline, rf_pipeline)
    rf_top5 = rf_imp_df.head(5).copy()

    # Best validation row per candidate model & default 0.50 comparison
    lr_best_val = search_df[search_df["model"] == "Tuned Logistic Regression"].sort_values(
        by=["business_cost_inr", "f1"], ascending=[True, False]
    ).iloc[0]
    rf_best_val = search_df[search_df["model"] == "Tuned Random Forest"].sort_values(
        by=["business_cost_inr", "f1"], ascending=[True, False]
    ).iloc[0]
    val_selected_default = search_df[
        (search_df["model"] == selected_model_name) & (search_df["threshold"] == 0.50)
    ].iloc[0]

    # Save model metadata JSON
    metadata = {
        "selected_model": selected_model_name,
        "selected_hyperparameters": selected_params,
        "selected_threshold": selected_threshold,
        "selection_criterion": "Minimum validation business cost (FN * 1200 + FP * 300)",
        "business_costs_inr": {"false_negative": FN_COST_INR, "false_positive": FP_COST_INR},
        "threshold_grid": {"min": 0.10, "max": 0.90, "step": 0.05, "count": len(THRESHOLDS)},
        "features": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        },
        "split_row_counts": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "validation_results": {
            "selected_model_at_selected_threshold": {
                k: (round(v, 4) if isinstance(v, float) else int(v) if isinstance(v, (np.integer, int)) else v)
                for k, v in best_row.to_dict().items()
                if k != "model"
            },
            "selected_model_at_default_0_50": {
                k: (round(v, 4) if isinstance(v, float) else int(v) if isinstance(v, (np.integer, int)) else v)
                for k, v in val_selected_default.to_dict().items()
                if k != "model"
            },
            "tuned_logistic_best_cost": {
                k: (round(v, 4) if isinstance(v, float) else int(v) if isinstance(v, (np.integer, int)) else v)
                for k, v in lr_best_val.to_dict().items()
                if k != "model"
            },
            "tuned_random_forest_best_cost": {
                k: (round(v, 4) if isinstance(v, float) else int(v) if isinstance(v, (np.integer, int)) else v)
                for k, v in rf_best_val.to_dict().items()
                if k != "model"
            },
        },
        "test_results_single_evaluation": {
            "at_selected_threshold": {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_metrics_selected.items()
            },
            "at_default_0_50_reference": {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_metrics_default.items()
            },
        },
        "joblib_reload_predictions_identical": True,
        "rf_top5_features": [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 6)}
            for _, r in rf_top5.iterrows()
        ],
        "logistic_regression_interpretations": [
            {
                "feature": item["feature"],
                "coefficient": round(item["coefficient"], 6),
                "odds_ratio": round(item["odds_ratio"], 6),
                "interpretation": item["interpretation"],
            }
            for item in lr_interpretations
        ],
        "artifacts": {
            "model_joblib": str(MODEL_PATH),
            "test_scores_csv": str(TEST_SCORES_PATH),
            "threshold_search_csv": str(THRESHOLD_SEARCH_PATH),
            "threshold_report_txt": str(THRESHOLD_REPORT_PATH),
            "final_report_txt": str(FINAL_REPORT_PATH),
        },
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Build Task 6 threshold & cost report
    THRESHOLD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    thresh_lines = [
        "=" * 76,
        "PART B — TASK 6: VALIDATION THRESHOLD & BUSINESS COST ANALYSIS",
        "=" * 76,
        f"Business Cost Formula : FN * INR {FN_COST_INR} + FP * INR {FP_COST_INR}",
        f"Thresholds Searched   : 0.10 to 0.90 in steps of 0.05 ({len(THRESHOLDS)} points per model)",
        f"Selection Scope       : Validation set ONLY ({len(val_df)} rows, {int(y_val.sum())} churners)",
        "",
        "CANDIDATE MODEL COMPARISON (Validation Best-Cost Thresholds):",
        (
            f"  Tuned Logistic Regression (C={best_lr_c:g}) -> best threshold={lr_best_val['threshold']:.2f}, "
            f"cost=INR {int(lr_best_val['business_cost_inr']):,}, "
            f"F1={lr_best_val['f1']:.4f}, precision={lr_best_val['precision']:.4f}, recall={lr_best_val['recall']:.4f}"
        ),
        (
            f"  Tuned Random Forest ({best_rf_params}) -> best threshold={rf_best_val['threshold']:.2f}, "
            f"cost=INR {int(rf_best_val['business_cost_inr']):,}, "
            f"F1={rf_best_val['f1']:.4f}, precision={rf_best_val['precision']:.4f}, recall={rf_best_val['recall']:.4f}"
        ),
        "",
        f"SELECTED MODEL     : {selected_model_name}",
        f"SELECTED THRESHOLD : {selected_threshold:.2f} (lowest validation cost: INR {int(best_row['business_cost_inr']):,})",
        (
            f"VALIDATION SAVINGS : INR {int(val_selected_default['business_cost_inr']) - int(best_row['business_cost_inr']):,} "
            f"saved vs default threshold 0.50 (INR {int(val_selected_default['business_cost_inr']):,} -> INR {int(best_row['business_cost_inr']):,})"
        ),
        "",
        "FULL VALIDATION THRESHOLD SEARCH TABLE:",
        search_df.round(4).to_string(index=False),
        "=" * 76,
    ]
    THRESHOLD_REPORT_PATH.write_text("\n".join(thresh_lines) + "\n", encoding="utf-8")

    # Build Task 7 final evaluation, persistence, and interpretability report
    final_lines = [
        "=" * 76,
        "PART B — TASK 7: FINAL TEST EVALUATION, PERSISTENCE & INTERPRETABILITY",
        "=" * 76,
        f"Selected Model        : {selected_model_name} ({selected_params})",
        f"Selected Threshold    : {selected_threshold:.2f} (chosen on validation set)",
        f"Untouched Test Set    : {len(test_df)} rows ({int(y_test.sum())} churners), evaluated ONCE",
        "",
        "1. FINAL TEST SET EVALUATION (at selected threshold)",
        "-" * 76,
        f"Confusion Matrix (TN / FP / FN / TP) : {test_metrics_selected['tn']} / {test_metrics_selected['fp']} / {test_metrics_selected['fn']} / {test_metrics_selected['tp']}",
        f"Accuracy                             : {test_metrics_selected['accuracy']:.4f}",
        f"Precision (churn=1)                  : {test_metrics_selected['precision']:.4f}",
        f"Recall (churn=1)                     : {test_metrics_selected['recall']:.4f}",
        f"F1 Score (churn=1)                   : {test_metrics_selected['f1']:.4f}",
        f"Business Cost (FN*1200 + FP*300)     : INR {test_metrics_selected['business_cost_inr']:,}",
        "",
        "Default Threshold 0.50 Comparison (same model on test set):",
        f"  TN/FP/FN/TP={test_metrics_default['tn']}/{test_metrics_default['fp']}/{test_metrics_default['fn']}/{test_metrics_default['tp']} | "
        f"Precision={test_metrics_default['precision']:.4f} | Recall={test_metrics_default['recall']:.4f} | "
        f"F1={test_metrics_default['f1']:.4f} | Cost=INR {test_metrics_default['business_cost_inr']:,}",
        (
            f"  Test cost savings from threshold tuning: "
            f"INR {test_metrics_default['business_cost_inr'] - test_metrics_selected['business_cost_inr']:,}"
        ),
        "",
        "2. RANDOM FOREST TOP-5 FEATURE IMPORTANCES",
        "-" * 76,
        rf_top5.round(6).to_string(index=False),
        "",
        "3. LOGISTIC REGRESSION COEFFICIENT INTERPRETATIONS",
        "-" * 76,
    ]
    for idx, item in enumerate(lr_interpretations, start=1):
        final_lines.append(
            f"  {idx}. {item['feature']} | coef={item['coefficient']:+.4f} | odds_ratio={item['odds_ratio']:.4f}"
        )
        final_lines.append(f"     {item['interpretation']}")
    final_lines.extend(
        [
            "",
            "4. ARTIFACT PERSISTENCE & RELOAD VERIFICATION",
            "-" * 76,
            f"Saved pipeline          : {MODEL_PATH}",
            "Reload verification     : PASSED (identical probabilities and class predictions on test set)",
            f"Test scores CSV         : {TEST_SCORES_PATH} ({len(test_scores_df)} rows, cols={list(test_scores_df.columns)})",
            f"Threshold search CSV    : {THRESHOLD_SEARCH_PATH} ({len(search_df)} rows)",
            f"Model metadata JSON     : {MODEL_METADATA_PATH}",
            "=" * 76,
        ]
    )
    FINAL_REPORT_PATH.write_text("\n".join(final_lines) + "\n", encoding="utf-8")

    # Print both reports
    print(THRESHOLD_REPORT_PATH.read_text(encoding="utf-8"))
    print(FINAL_REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
