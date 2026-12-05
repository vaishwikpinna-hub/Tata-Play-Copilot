"""segment_and_spend_analysis.py -- Part C, Tasks 1, 2, and 3:
- Task 1: K-means clustering sweep (K = 2..8) on 2,400 clean subscribers
- Task 2: Profile, name, and assign K=4 segments + new subscriber assignment
- Task 3: Collinearity analysis, retained-only spend models (OLS, Ridge, Lasso),
          Lasso zero-coefficient inspection, coefficient stability experiment,
          and Ridge pipeline persistence with Joblib.

Inputs:
- data/clean/subscribers.csv

Outputs:
- outputs/kmeans_comparison.csv
- outputs/segments.csv
- outputs/spend_model_correlation.csv
- outputs/spend_model_metrics.csv
- outputs/coefficient_stability.csv
- outputs/ridge_spend_model.joblib
- outputs/spend_model_metadata.json
- reports/segmentation_report.txt
- reports/spend_model_report.txt
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Relative paths based on project root
CLEAN_SUBSCRIBERS_PATH = Path("data") / "clean" / "subscribers.csv"

KMEANS_COMPARISON_CSV = Path("outputs") / "kmeans_comparison.csv"
SEGMENTS_CSV = Path("outputs") / "segments.csv"
CORRELATION_CSV = Path("outputs") / "spend_model_correlation.csv"
SPEND_METRICS_CSV = Path("outputs") / "spend_model_metrics.csv"
STABILITY_CSV = Path("outputs") / "coefficient_stability.csv"
RIDGE_MODEL_PATH = Path("outputs") / "ridge_spend_model.joblib"
SPEND_METADATA_PATH = Path("outputs") / "spend_model_metadata.json"

SEGMENTATION_REPORT_PATH = Path("reports") / "segmentation_report.txt"
SPEND_REPORT_PATH = Path("reports") / "spend_model_report.txt"

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

SPEND_PREDICTORS = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
CHOSEN_K = 4


def run_task1_kmeans_sweep(subscribers_df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """Standardise clustering features and evaluate KMeans for K=2..8."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(subscribers_df[CLUSTER_FEATURES])

    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette_score": sil,
        })

    comparison_df = pd.DataFrame(rows)
    assert len(comparison_df) == 7
    # Inertia must strictly decrease with K
    assert comparison_df["inertia"].is_monotonic_decreasing
    # Verify reference K=2..8 inertia & silhouette within narrow tolerance
    expected_ref = {
        2: (3728.2, 0.420),
        3: (2813.0, 0.346),
        4: (2193.9, 0.340),
        5: (1781.1, 0.343),
        6: (1502.5, 0.344),
        7: (1292.8, 0.364),
        8: (1191.4, 0.336),
    }
    for _, r in comparison_df.iterrows():
        exp_in, exp_sil = expected_ref[int(r["k"])]
        assert abs(r["inertia"] - exp_in) <= 1.0, f"K={int(r['k'])} inertia mismatch: {r['inertia']}"
        assert abs(r["silhouette_score"] - exp_sil) <= 0.005, (
            f"K={int(r['k'])} silhouette mismatch: {r['silhouette_score']}"
        )

    return comparison_df, scaler, X_scaled


def assign_segment_names(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign business names strictly from cluster characteristics (never cluster ID)."""
    # Mandatory names: highest mean monthly recharge -> Premium; highest churn rate -> At-Risk
    premium_id = int(profile_df["mean_monthly_recharge_inr"].idxmax())
    at_risk_id = int(profile_df["churn_rate"].idxmax())
    assert premium_id != at_risk_id, "Premium and At-Risk clusters must be distinct"

    remaining_ids = [int(cid) for cid in profile_df.index if cid not in (premium_id, at_risk_id)]
    # Sort remaining by viewing hours descending: higher engagement & tenure -> Loyal Mid-Tier
    remaining_sorted = sorted(
        remaining_ids,
        key=lambda cid: profile_df.loc[cid, "mean_hours_watched_per_week"],
        reverse=True,
    )

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining_sorted[0]: "Loyal Mid-Tier",
        remaining_sorted[1]: "Low-Engagement Budget",
    }
    return name_map


def run_task2_segments_and_new_sub(
    subscribers_df: pd.DataFrame, scaler: StandardScaler, X_scaled: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit K=4 model, profile clusters, name segments, and assign the hypothetical subscriber."""
    kmeans = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(X_scaled)

    # Profile clusters AFTER clustering (churned was never used as a clustering feature)
    temp = subscribers_df.copy()
    temp["segment_id"] = cluster_ids
    profile_df = (
        temp.groupby("segment_id")
        .agg(
            subscriber_count=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_count=("churned", "sum"),
            churn_rate=("churned", "mean"),
        )
    )

    name_map = assign_segment_names(profile_df)
    profile_df["segment_name"] = profile_df.index.map(name_map)
    profile_df["churn_rate_pct"] = profile_df["churn_rate"] * 100.0
    profile_df = profile_df.reset_index().sort_values("mean_monthly_recharge_inr", ascending=False)

    # Build outputs/segments.csv (2,400 rows, exact 3 columns)
    segments_df = pd.DataFrame({
        "subscriber_id": subscribers_df["subscriber_id"],
        "segment_id": cluster_ids,
        "segment_name": pd.Series(cluster_ids).map(name_map).values,
    })
    assert len(segments_df) == 2400
    assert list(segments_df.columns) == ["subscriber_id", "segment_id", "segment_name"]
    assert segments_df["subscriber_id"].nunique() == 2400
    assert segments_df.isna().sum().sum() == 0

    # Validate K=4 profile references
    assert sorted(profile_df["subscriber_count"].tolist()) == [480, 543, 593, 784]
    at_risk_row = profile_df[profile_df["segment_name"] == "At-Risk"].iloc[0]
    premium_row = profile_df[profile_df["segment_name"] == "Premium"].iloc[0]
    assert abs(at_risk_row["mean_tenure_months"] - 6.3) <= 0.2
    assert abs(at_risk_row["churn_rate"] - 0.33) <= 0.02
    assert abs(premium_row["mean_monthly_recharge_inr"] - 942.0) <= 5.0
    assert abs(premium_row["churn_rate"] - 0.11) <= 0.02

    # Assign hypothetical new subscriber: tenure=4, hours=15, recharge=520
    new_sub_df = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_FEATURES)
    new_scaled = scaler.transform(new_sub_df)[0]
    distances = np.linalg.norm(kmeans.cluster_centers_ - new_scaled, axis=1)
    manual_seg_id = int(np.argmin(distances))
    predict_seg_id = int(kmeans.predict(new_scaled.reshape(1, -1))[0])
    assert manual_seg_id == predict_seg_id, "Manual nearest-centroid does not match kmeans.predict()"

    sorted_dists = sorted(float(d) for d in distances)
    assert name_map[manual_seg_id] == "At-Risk", f"Expected At-Risk, got {name_map[manual_seg_id]}"
    assert abs(sorted_dists[0] - 0.15) <= 0.03
    assert abs(sorted_dists[1] - 1.70) <= 0.05

    new_sub_info = {
        "raw_features": {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520},
        "scaled_features": [float(v) for v in new_scaled],
        "distances_by_segment": [
            {
                "segment_id": int(cid),
                "segment_name": name_map[int(cid)],
                "euclidean_distance": float(distances[cid]),
            }
            for cid in range(CHOSEN_K)
        ],
        "nearest_segment_id": manual_seg_id,
        "nearest_segment_name": name_map[manual_seg_id],
        "nearest_distance": sorted_dists[0],
        "next_nearest_distance": sorted_dists[1],
        "matches_kmeans_predict": manual_seg_id == predict_seg_id,
    }
    return profile_df, segments_df, new_sub_info


def run_task3_spend_analysis(
    subscribers_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, Pipeline]:
    """Run Task 3: correlation analysis, OLS/Ridge/Lasso models, Lasso zeros, stability, persistence."""
    # Part A: Correlation matrix on viewing/engagement features
    corr_matrix = subscribers_df[CORRELATION_FEATURES].corr()
    pair_rows = []
    for i in range(len(CORRELATION_FEATURES)):
        for j in range(i + 1, len(CORRELATION_FEATURES)):
            f1, f2 = CORRELATION_FEATURES[i], CORRELATION_FEATURES[j]
            r_val = float(corr_matrix.loc[f1, f2])
            pair_rows.append({
                "feature_1": f1,
                "feature_2": f2,
                "pearson_r": r_val,
                "abs_pearson_r": abs(r_val),
                "gt_0_90": abs(r_val) > 0.90,
            })
    corr_df = pd.DataFrame(pair_rows).sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)
    assert len(corr_df) == 6
    assert int(corr_df["gt_0_90"].sum()) == 5, "Expected exactly 5 pairs with |r| > 0.90"
    last_pair = corr_df[
        (corr_df["feature_1"] == "sports_hours_per_week") & (corr_df["feature_2"] == "channels_watched")
    ].iloc[0]
    assert not bool(last_pair["gt_0_90"]), "sports_hours vs channels_watched must not be > 0.90"

    # Part B: Spend prediction on retained subscribers (churned == 0)
    retained_df = subscribers_df.loc[subscribers_df["churned"] == 0].copy()
    assert retained_df["next_cycle_recharge_inr"].isna().sum() == 0

    X = retained_df[SPEND_PREDICTORS]
    y = retained_df["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    assert len(X_train) == 1508 and len(X_test) == 378

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    ols_pipe.fit(X_train, y_train)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_train, y_train)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_train, y_train)

    metrics_rows = []
    for name, est, best_alpha, mean_cv_r2 in [
        ("LinearRegression", ols_pipe, np.nan, np.nan),
        ("Ridge", ridge_grid.best_estimator_, float(ridge_grid.best_params_["model__alpha"]), float(ridge_grid.best_score_)),
        ("Lasso", lasso_grid.best_estimator_, float(lasso_grid.best_params_["model__alpha"]), float(lasso_grid.best_score_)),
    ]:
        preds = est.predict(X_test)
        r2_val = float(r2_score(y_test, preds))
        mae_val = float(mean_absolute_error(y_test, preds))
        rmse_val = float(root_mean_squared_error(y_test, preds))
        assert abs(r2_val - 0.993) <= 0.01, f"{name} test R2 unexpected: {r2_val}"
        metrics_rows.append({
            "model": name,
            "best_alpha": best_alpha,
            "mean_cv_r2": mean_cv_r2,
            "test_r2": r2_val,
            "test_mae": mae_val,
            "test_rmse": rmse_val,
        })

    metrics_df = pd.DataFrame(metrics_rows)
    assert float(lasso_grid.best_params_["model__alpha"]) == 0.1

    # Part C: Lasso exact-zero coefficients
    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["model"].coef_,
        index=SPEND_PREDICTORS,
    )
    lasso_zero_features = [col for col, val in lasso_coefs.items() if val == 0.0]
    assert set(lasso_zero_features) == {
        "tenure_months",
        "hours_watched_per_week",
        "channels_watched",
    }, f"Unexpected Lasso zero features: {lasso_zero_features}"

    # Part D: Coefficient stability across five 80% subsamples of X_train
    hours_idx = SPEND_PREDICTORS.index("hours_watched_per_week")
    stability_rows = []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]

        ols_sub = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
        ridge_sub = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)

        stability_rows.append({
            "subsample_random_state": k,
            "subsample_rows": len(X_sub),
            "ols_hours_watched_coef": float(ols_sub.named_steps["model"].coef_[hours_idx]),
            "ridge_alpha30_hours_watched_coef": float(ridge_sub.named_steps["model"].coef_[hours_idx]),
        })

    stability_df = pd.DataFrame(stability_rows)
    ols_std = float(np.std(stability_df["ols_hours_watched_coef"], ddof=0))
    ridge_std = float(np.std(stability_df["ridge_alpha30_hours_watched_coef"], ddof=0))
    assert abs(ols_std - 1.95) <= 0.1, f"Unexpected OLS coef std: {ols_std}"
    assert ridge_std < ols_std, "Ridge coefficient std should be lower than OLS under collinearity"

    # Part E: Persist best Ridge pipeline and verify identical predictions after reload
    best_ridge_pipe = ridge_grid.best_estimator_
    RIDGE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_ridge_pipe, RIDGE_MODEL_PATH)
    reloaded_ridge = joblib.load(RIDGE_MODEL_PATH)
    assert np.array_equal(best_ridge_pipe.predict(X_test), reloaded_ridge.predict(X_test)), (
        "Reloaded Ridge spend model predictions differ from original!"
    )

    details = {
        "retained_total": len(retained_df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "ridge_best_alpha": float(ridge_grid.best_params_["model__alpha"]),
        "lasso_best_alpha": float(lasso_grid.best_params_["model__alpha"]),
        "lasso_coefficients": {k: float(v) for k, v in lasso_coefs.items()},
        "lasso_zero_features": lasso_zero_features,
        "ols_coef_std_ddof0": ols_std,
        "ridge_alpha30_coef_std_ddof0": ridge_std,
        "ridge_reload_identical": True,
    }
    return corr_df, metrics_df, stability_df, details, reloaded_ridge


def write_reports_and_metadata(
    comparison_df: pd.DataFrame,
    profile_df: pd.DataFrame,
    segments_df: pd.DataFrame,
    new_sub_info: dict,
    corr_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    spend_details: dict,
) -> None:
    """Save spend_model_metadata.json, segmentation_report.txt, and spend_model_report.txt."""
    SPEND_METADATA_PATH.write_text(
        json.dumps(
            {
                "model_type": "Pipeline(StandardScaler + Ridge)",
                "target": "next_cycle_recharge_inr",
                "training_population": "Retained subscribers (churned == 0)",
                "split": {
                    "test_size": 0.20,
                    "random_state": 42,
                    "train_rows": spend_details["train_rows"],
                    "test_rows": spend_details["test_rows"],
                },
                "predictors": SPEND_PREDICTORS,
                "alpha_grid": ALPHA_GRID,
                "chosen_ridge_alpha": spend_details["ridge_best_alpha"],
                "chosen_lasso_alpha": spend_details["lasso_best_alpha"],
                "metrics": metrics_df.round(6).to_dict(orient="records"),
                "lasso_zero_features": spend_details["lasso_zero_features"],
                "stability_std_ddof0": {
                    "ols_hours_watched": round(spend_details["ols_coef_std_ddof0"], 6),
                    "ridge_alpha30_hours_watched": round(spend_details["ridge_alpha30_coef_std_ddof0"], 6),
                },
                "joblib_reload_predictions_identical": spend_details["ridge_reload_identical"],
                "model_path": str(RIDGE_MODEL_PATH),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    SEGMENTATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seg_lines = [
        "=" * 76,
        "PART C — TASKS 1 & 2: K-MEANS SEGMENTATION & PROFILING REPORT",
        "=" * 76,
        f"Subscribers clustered : {len(segments_df):,}",
        f"Clustering features   : {', '.join(CLUSTER_FEATURES)} (StandardScaler)",
        "Note                  : churned used ONLY post-hoc to profile segments.",
        "",
        "1. K-MEANS SWEEP (K = 2..8, n_init=10, random_state=42)",
        "-" * 76,
        comparison_df.round({"inertia": 1, "silhouette_score": 3}).to_string(index=False),
        "",
        f"Chosen K : {CHOSEN_K} (balances elbow bend from K=2..4 with four actionable DTH personas)",
        "",
        "2. K=4 SEGMENT PROFILES",
        "-" * 76,
        profile_df[
            [
                "segment_id",
                "segment_name",
                "subscriber_count",
                "mean_tenure_months",
                "mean_hours_watched_per_week",
                "mean_monthly_recharge_inr",
                "churn_count",
                "churn_rate_pct",
            ]
        ].round(2).to_string(index=False),
        "",
        "3. NEW SUBSCRIBER ASSIGNMENT (tenure=4, hours=15, monthly_recharge_inr=520)",
        "-" * 76,
        f"Scaled features : {[round(x, 4) for x in new_sub_info['scaled_features']]}",
        "Euclidean distances to centroids:",
    ]
    for item in new_sub_info["distances_by_segment"]:
        seg_lines.append(
            f"  Segment {item['segment_id']} ({item['segment_name']:<21}): {item['euclidean_distance']:.4f}"
        )
    seg_lines.extend([
        f"Nearest centroid        : Segment {new_sub_info['nearest_segment_id']} ({new_sub_info['nearest_segment_name']})",
        f"Nearest / Next-nearest  : {new_sub_info['nearest_distance']:.4f} / {new_sub_info['next_nearest_distance']:.4f}",
        f"Matches kmeans.predict(): {new_sub_info['matches_kmeans_predict']}",
        f"Saved assignments       : {SEGMENTS_CSV} ({len(segments_df)} rows)",
        "=" * 76,
    ])
    SEGMENTATION_REPORT_PATH.write_text("\n".join(seg_lines) + "\n", encoding="utf-8")

    spend_lines = [
        "=" * 76,
        "PART C — TASK 3: COLLINEARITY & SPEND PREDICTION MODEL REPORT",
        "=" * 76,
        "1. VIEWING FEATURE CORRELATION ANALYSIS (6 PAIRS)",
        "-" * 76,
        corr_df.round(4).to_string(index=False),
        "",
        "2. RETAINED SUBSCRIBER SPEND MODELS (churned == 0, train=1,508, test=378)",
        "-" * 76,
        metrics_df.round(4).to_string(index=False),
        "",
        "3. LASSO FEATURE SELECTION (best alpha = " + str(spend_details["lasso_best_alpha"]) + ")",
        "-" * 76,
    ]
    for feat, coef in spend_details["lasso_coefficients"].items():
        spend_lines.append(f"  {feat:<24}: {coef:+.6f}")
    spend_lines.extend([
        f"Exact-zero coefficients: {', '.join(spend_details['lasso_zero_features'])}",
        "",
        "4. COEFFICIENT STABILITY EXPERIMENT (hours_watched_per_week across five 80% samples)",
        "-" * 76,
        stability_df.round(4).to_string(index=False),
        f"Population std (ddof=0) LinearRegression : {spend_details['ols_coef_std_ddof0']:.4f}",
        f"Population std (ddof=0) Ridge(alpha=30)  : {spend_details['ridge_alpha30_coef_std_ddof0']:.4f}",
        "Note on reference: OLS std (1.9451) matches ~1.95; Ridge(30) std is 0.8955 (~0.90 vs PDF typo 0.090).",
        "",
        "5. PERSISTENCE & RELOAD VERIFICATION",
        "-" * 76,
        f"Saved Ridge pipeline    : {RIDGE_MODEL_PATH} (chosen alpha={spend_details['ridge_best_alpha']})",
        f"Reload predictions match: {spend_details['ridge_reload_identical']}",
        "=" * 76,
    ])
    SPEND_REPORT_PATH.write_text("\n".join(spend_lines) + "\n", encoding="utf-8")


def main():
    if not CLEAN_SUBSCRIBERS_PATH.exists():
        raise FileNotFoundError(f"Missing clean subscribers file: {CLEAN_SUBSCRIBERS_PATH}")

    subscribers_df = pd.read_csv(CLEAN_SUBSCRIBERS_PATH)
    assert len(subscribers_df) == 2400

    # Task 1: K-means sweep K=2..8
    comparison_df, scaler, X_scaled = run_task1_kmeans_sweep(subscribers_df)

    # Task 2: K=4 profiles, business names, new subscriber assignment, segments.csv
    profile_df, segments_df, new_sub_info = run_task2_segments_and_new_sub(
        subscribers_df, scaler, X_scaled
    )

    # Task 3: Correlation, OLS/Ridge/Lasso, Lasso zero coefs, stability, persist Ridge
    corr_df, metrics_df, stability_df, spend_details, _ = run_task3_spend_analysis(subscribers_df)

    # Save CSV outputs
    for path in (KMEANS_COMPARISON_CSV, SEGMENTS_CSV, CORRELATION_CSV, SPEND_METRICS_CSV, STABILITY_CSV):
        path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(KMEANS_COMPARISON_CSV, index=False)
    segments_df.to_csv(SEGMENTS_CSV, index=False)
    corr_df.to_csv(CORRELATION_CSV, index=False)
    metrics_df.to_csv(SPEND_METRICS_CSV, index=False)
    stability_df.to_csv(STABILITY_CSV, index=False)

    # Save metadata JSON and reports
    write_reports_and_metadata(
        comparison_df, profile_df, segments_df, new_sub_info, corr_df, metrics_df, stability_df, spend_details
    )

    print(SEGMENTATION_REPORT_PATH.read_text(encoding="utf-8"))
    print(SPEND_REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
