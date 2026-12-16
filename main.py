"""
End-to-end orchestration script for the Ames Housing Regularized Regression pipeline.

Executes dataset loading, stratified 80/20 split auditing, EDA visualizations,
5-fold CV benchmarking (Ridge, Lasso, Elastic Net, GBDT, WeightedBlend, RidgeStack),
holdout residual & price-tier diagnostics, training-only outlier sensitivity analysis,
and validated prediction/summary export.
"""

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    HAS_LIGHTGBM,
    N_SPLITS,
    OUTPUTS_DIR,
    TARGET,
    to_project_relative,
)
from src.data_loader import audit_train_test_split, load_dataset
from src.diagnostics import run_holdout_diagnostics
from src.models import run_cv_benchmark
from src.visualization import (
    plot_collinearity_and_skewness,
    plot_ensemble_diversity_and_weights,
    plot_feature_distributions,
    plot_high_leverage_outliers,
    plot_holdout_diagnostics,
    plot_model_cv_comparison,
    plot_raw_vs_log_target,
    plot_regularization_analysis,
    plot_target_distribution,
    plot_tier_and_outlier_sensitivity,
)


def validate_and_save_predictions(
    test_df: pd.DataFrame,
    pred_log: np.ndarray,
    output_path: Path,
) -> Dict[str, Any]:
    """
    Invert log1p predictions, enforce output integrity assertions, and save holdout CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = test_df[TARGET].to_numpy(dtype=float)
    y_pred = np.expm1(pred_log)

    assert len(y_pred) == len(test_df), f"Row mismatch: {len(y_pred)} vs {len(test_df)}"
    assert np.isfinite(y_pred).all(), "Non-finite predictions detected"
    assert (y_pred > 0).all(), "Non-positive SalePrice predictions detected"

    out_df = pd.DataFrame({
        "ActualSalePrice": y_true,
        "PredictedSalePrice": y_pred,
        "LogResidual": np.log1p(y_true) - pred_log,
        "PctError": (y_pred - y_true) / y_true * 100.0,
    })
    out_df.to_csv(output_path, index=False)

    actual_q = np.quantile(y_true, [0.05, 0.25, 0.50, 0.75, 0.95])
    pred_q = np.quantile(y_pred, [0.05, 0.25, 0.50, 0.75, 0.95])

    return {
        "predictions_path": to_project_relative(output_path),
        "rows": int(len(out_df)),
        "actual_quantiles": [float(v) for v in actual_q],
        "pred_quantiles": [float(v) for v in pred_q],
    }


def main() -> None:
    """Run the complete Ames Housing regression pipeline and persist figures and artifacts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset()
    print(f"=== Dataset Loaded: {bundle.dataset_path} ===")
    print(f"GBDT Backend: {'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoostingRegressor'}")
    print(
        f"Shapes -> full={bundle.full_df.shape}, train={bundle.train_df.shape}, "
        f"test={bundle.test_df.shape}, features={len(bundle.feature_cols)}"
    )

    audit = audit_train_test_split(
        bundle.full_df, bundle.train_df, bundle.test_df, bundle.feature_cols
    )
    print("\n=== Split Balance & Overlap Audit ===")
    print(
        f"Exact duplicates in full: {audit['duplicate_rows_in_full']} | "
        f"Train/Test structural signature overlap: {audit['signature_overlap_train_test']}"
    )
    print(f"Adversarial Validation AUC (Train vs Holdout Test): {audit['adv_auc_train_vs_test']:.4f}")

    # Exploratory & split-validation visualizations
    plot_raw_vs_log_target(bundle.full_df[TARGET].to_numpy())
    plot_collinearity_and_skewness(bundle.full_df)
    plot_high_leverage_outliers(bundle.full_df)
    plot_target_distribution(bundle.train_df, bundle.test_df)
    plot_feature_distributions(bundle.train_df, bundle.test_df)

    # 5-fold CV benchmark across Ridge, Lasso, Elastic Net, GBDT, Blend, and Stack
    bench_res = run_cv_benchmark(
        X_train=bundle.train_df[bundle.feature_cols],
        y_train=bundle.train_df[TARGET].to_numpy(),
        X_test=bundle.test_df[bundle.feature_cols],
        y_test=bundle.test_df[TARGET].to_numpy(),
        n_splits=N_SPLITS,
    )
    print("\n=== 5-Fold CV & Holdout Benchmark (log1p SalePrice) ===")
    print(bench_res["metrics_df"].to_string(index=False))
    print("Optimal Simplex Blend Weights:", {k: round(v, 4) for k, v in bench_res["blend_weights"].items()})

    print("\n=== Regularization Diagnostics (Ridge vs Lasso vs Elastic Net) ===")
    reg_df = pd.DataFrame.from_dict(bench_res["regularization"]["summary"], orient="index")
    print(reg_df.to_string())

    plot_model_cv_comparison(bench_res["metrics_df"])
    plot_ensemble_diversity_and_weights(bench_res)
    plot_regularization_analysis(bench_res["regularization"])

    # Holdout residual diagnostics, price-tier error breakdown & training-only outlier sensitivity
    diag_res = run_holdout_diagnostics(
        train_df=bundle.train_df,
        test_df=bundle.test_df,
        feature_cols=bundle.feature_cols,
        bench_res=bench_res,
        n_splits=N_SPLITS,
    )
    print(f"\n=== Holdout Residual Diagnostics ({diag_res['best_model_name']}) ===")
    print("Residual Stats:", {k: round(v, 4) for k, v in diag_res["residual_stats"].items()})
    print("\n=== Holdout Price-Tier Breakdown ===")
    print(diag_res["tier_breakdown_df"].to_string(index=False))

    sens = diag_res["outlier_sensitivity"]
    print(
        f"\n=== Outlier Sensitivity (Excluded {sens['n_train_outliers_excluded']} Partial-Sale "
        f"Outliers in Train Only; {sens['n_test_outliers_untouched']} in Untouched Test) ==="
    )
    print(sens["comparison_df"].to_string(index=False))

    plot_holdout_diagnostics(diag_res, bundle.test_df)
    plot_tier_and_outlier_sensitivity(diag_res)

    pred_info = validate_and_save_predictions(
        test_df=bundle.test_df,
        pred_log=diag_res["y_pred_log"],
        output_path=OUTPUTS_DIR / "holdout_predictions.csv",
    )
    print("\n=== Holdout Prediction Sanity Check Passed ===")
    print(f"Saved: {pred_info['predictions_path']} ({pred_info['rows']} rows)")
    print("Actual Quantiles [5,25,50,75,95%]:", [round(x, 1) for x in pred_info["actual_quantiles"]])
    print("Pred   Quantiles [5,25,50,75,95%]:", [round(x, 1) for x in pred_info["pred_quantiles"]])

    summary_payload = {
        "dataset_path": bundle.dataset_path,
        "gbdt_backend": "LightGBM" if HAS_LIGHTGBM else "HistGradientBoostingRegressor",
        "shapes": {
            "full": list(bundle.full_df.shape),
            "train": list(bundle.train_df.shape),
            "test": list(bundle.test_df.shape),
            "features": len(bundle.feature_cols),
        },
        "audit": audit,
        "benchmark_metrics": bench_res["metrics_df"].to_dict(orient="records"),
        "blend_weights": bench_res["blend_weights"],
        "regularization_summary": bench_res["regularization"]["summary"],
        "top_elasticnet_coefficients": bench_res["regularization"]["top_coefficients_df"]
        .head(15)
        .to_dict(orient="records"),
        "holdout_diagnostics": {
            "best_model_name": diag_res["best_model_name"],
            "overall_holdout_metrics": diag_res["overall_holdout_metrics"],
            "residual_stats": diag_res["residual_stats"],
            "tier_breakdown": diag_res["tier_breakdown_df"].to_dict(orient="records"),
            "outlier_sensitivity": {
                "n_train_outliers_excluded": sens["n_train_outliers_excluded"],
                "n_test_outliers_untouched": sens["n_test_outliers_untouched"],
                "comparison": sens["comparison_df"].to_dict(orient="records"),
            },
        },
        "predictions": pred_info,
    }
    with open(OUTPUTS_DIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Summary JSON saved to {OUTPUTS_DIR / 'experiment_summary.json'}")


if __name__ == "__main__":
    main()
