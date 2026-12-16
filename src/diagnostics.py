"""
Holdout residual diagnostics, price-tier error breakdown, and outlier sensitivity analysis.

Evaluates the best ensemble on the untouched 20% holdout split, inspects residual
normality and heteroscedasticity, quantifies errors across SalePrice quartiles, and
measures the effect of excluding extreme Partial-sale outliers strictly from training folds.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, shapiro
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold

from src.config import N_SPLITS, RANDOM_STATE, TARGET
from src.models import _fit_blend_weights, eval_log_predictions, make_model_pipelines


def _identify_partial_grliv_outliers(df: pd.DataFrame) -> pd.Series:
    """Flag extreme GrLivArea > 4,000 sq ft homes sold below $300,000."""
    return (df["GrLivArea"] > 4000) & (df[TARGET] < 300000)


def _compute_price_tier_breakdown(
    y_true_usd: np.ndarray,
    y_pred_usd: np.ndarray,
) -> pd.DataFrame:
    """Compute RMSLE, dollar RMSE, MAE, and MdAPE (%) across holdout SalePrice quartiles."""
    tiers = pd.qcut(
        y_true_usd,
        q=4,
        labels=["Q1: Budget", "Q2: Mid-Low", "Q3: Mid-High", "Q4: Luxury"],
    )
    rows: List[Dict[str, Any]] = []
    for tier_name in ["Q1: Budget", "Q2: Mid-Low", "Q3: Mid-High", "Q4: Luxury"]:
        mask = np.asarray(tiers == tier_name)
        yt = y_true_usd[mask]
        yp = np.maximum(y_pred_usd[mask], 0.0)
        ape = np.abs(yt - yp) / np.maximum(yt, 1.0) * 100.0
        rows.append({
            "price_tier": tier_name,
            "count": int(mask.sum()),
            "min_usd": float(yt.min()),
            "max_usd": float(yt.max()),
            "rmsle": float(root_mean_squared_error(np.log1p(yt), np.log1p(yp))),
            "rmse_dollar": float(root_mean_squared_error(yt, yp)),
            "mae_dollar": float(mean_absolute_error(yt, yp)),
            "mdape_pct": float(np.median(ape)),
        })
    return pd.DataFrame(rows)


def _run_outlier_sensitivity(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    baseline_metrics_df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Compare 5-fold OOF and untouched holdout RMSLE with vs. without training-only outliers.

    Outliers ((GrLivArea > 4000) & (SalePrice < 300000)) are dropped strictly from each
    training fold and from the full-train fit; validation folds and test_df remain untouched.
    """
    X_train = train_df[feature_cols]
    y_train_log = np.log1p(train_df[TARGET].to_numpy(dtype=float))
    X_test = test_df[feature_cols]
    y_test_log = np.log1p(test_df[TARGET].to_numpy(dtype=float))

    outlier_mask = _identify_partial_grliv_outliers(train_df).to_numpy()
    n_train_outliers = int(outlier_mask.sum())
    n_test_outliers = int(_identify_partial_grliv_outliers(test_df).sum())

    base_templates = make_model_pipelines(X_train, random_state=random_state)
    model_names = list(base_templates.keys())

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_splits = list(kf.split(X_train))

    oof_clean: Dict[str, np.ndarray] = {m: np.zeros(len(X_train)) for m in model_names}
    for tr_idx, va_idx in fold_splits:
        keep_tr = tr_idx[~outlier_mask[tr_idx]]
        X_tr, y_tr = X_train.iloc[keep_tr], y_train_log[keep_tr]
        X_va = X_train.iloc[va_idx]
        for m in model_names:
            pipe = clone(base_templates[m])
            pipe.fit(X_tr, y_tr)
            oof_clean[m][va_idx] = pipe.predict(X_va)

    # Fit nested OOF blend weights against full OOF targets (preserving the realistic
    # validation market mix) while base estimators exclude the training-fold outliers
    oof_mat = np.column_stack([oof_clean[m] for m in model_names])
    oof_blend = np.zeros(len(X_train))
    for tr_idx, va_idx in fold_splits:
        w_fold = _fit_blend_weights(oof_mat[tr_idx], y_train_log[tr_idx])
        oof_blend[va_idx] = oof_mat[va_idx] @ w_fold
    oof_clean["WeightedBlend"] = oof_blend

    # Fit on full train excluding training outliers and evaluate on untouched holdout test_df
    keep_full = np.where(~outlier_mask)[0]
    X_full_clean = X_train.iloc[keep_full]
    y_full_clean = y_train_log[keep_full]

    test_clean: Dict[str, np.ndarray] = {}
    for m in model_names:
        pipe = clone(base_templates[m])
        pipe.fit(X_full_clean, y_full_clean)
        test_clean[m] = pipe.predict(X_test)

    w_global = _fit_blend_weights(oof_mat, y_train_log)
    test_mat = np.column_stack([test_clean[m] for m in model_names])
    test_clean["WeightedBlend"] = test_mat @ w_global

    base_lookup = baseline_metrics_df.set_index("model")
    comp_rows: List[Dict[str, Any]] = []
    for m in model_names + ["WeightedBlend"]:
        base_oof = float(base_lookup.loc[m, "oof_rmsle"])
        base_test = float(base_lookup.loc[m, "test_rmsle"])
        clean_oof = float(root_mean_squared_error(y_train_log, oof_clean[m]))
        clean_test = float(root_mean_squared_error(y_test_log, test_clean[m]))
        comp_rows.append({
            "model": m,
            "oof_rmsle_with_outliers": base_oof,
            "oof_rmsle_excl_train_outliers": clean_oof,
            "test_rmsle_with_outliers": base_test,
            "test_rmsle_excl_train_outliers": clean_test,
            "test_delta_rmsle": clean_test - base_test,
        })

    return {
        "n_train_outliers_excluded": n_train_outliers,
        "n_test_outliers_untouched": n_test_outliers,
        "comparison_df": pd.DataFrame(comp_rows),
    }


def run_holdout_diagnostics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    bench_res: Dict[str, Any],
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Run residual checks, quartile error breakdown, and training-only outlier sensitivity analysis.
    """
    metrics_df = bench_res["metrics_df"]
    best_row = metrics_df.sort_values("oof_rmsle").iloc[0]
    best_model_name = str(best_row["model"])

    y_test_log = np.log1p(test_df[TARGET].to_numpy(dtype=float))
    y_pred_log = bench_res["test_preds"][best_model_name]
    y_test_usd = test_df[TARGET].to_numpy(dtype=float)
    y_pred_usd = np.maximum(np.expm1(y_pred_log), 0.0)

    log_residuals = y_test_log - y_pred_log
    r_fitted, p_fitted = pearsonr(y_pred_log, log_residuals)
    r_grliv, p_grliv = pearsonr(test_df["GrLivArea"].to_numpy(dtype=float), log_residuals)
    shapiro_stat, shapiro_p = shapiro(log_residuals)

    tier_df = _compute_price_tier_breakdown(y_test_usd, y_pred_usd)
    sensitivity = _run_outlier_sensitivity(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        baseline_metrics_df=metrics_df,
        n_splits=n_splits,
        random_state=random_state,
    )

    overall_metrics = eval_log_predictions(y_test_log, y_pred_log)

    return {
        "best_model_name": best_model_name,
        "overall_holdout_metrics": overall_metrics,
        "y_test_log": y_test_log,
        "y_pred_log": y_pred_log,
        "y_test_usd": y_test_usd,
        "y_pred_usd": y_pred_usd,
        "log_residuals": log_residuals,
        "residual_stats": {
            "mean_log_residual": float(np.mean(log_residuals)),
            "std_log_residual": float(np.std(log_residuals)),
            "pearson_vs_fitted": float(r_fitted),
            "p_vs_fitted": float(p_fitted),
            "pearson_vs_grlivarea": float(r_grliv),
            "p_vs_grlivarea": float(p_grliv),
            "shapiro_stat": float(shapiro_stat),
            "shapiro_p": float(shapiro_p),
        },
        "tier_breakdown_df": tier_df,
        "outlier_sensitivity": sensitivity,
    }
