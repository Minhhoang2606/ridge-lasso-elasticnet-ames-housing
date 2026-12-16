"""
Model factories, 5-fold cross-validation benchmark, ensembling, and regularization diagnostics.

Trains and evaluates Ridge, Lasso, Elastic Net, and multi-seed GBDT under an identical
leak-free CV protocol, computes nested-OOF weighted blends and Ridge stacking, and
extracts sparsity, coefficient, and regularization-path diagnostics.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.config import HAS_LIGHTGBM, N_SPLITS, RANDOM_STATE, SEEDS
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor


class MultiSeedGBDT(BaseEstimator, RegressorMixin):
    """
    Average predictions of multiple GBDT models initialized with different random seeds.

    Uses LightGBM (with consistent subsample_freq and depth/leaf constraints) when
    available, or scikit-learn's HistGradientBoostingRegressor otherwise.
    """

    def __init__(self, seeds: Optional[List[int]] = None, n_num_features: int = 0):
        self.seeds = seeds if seeds is not None else list(SEEDS)
        self.n_num_features = n_num_features

    def _build_single(self, seed: int):
        if HAS_LIGHTGBM:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=700,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=15,
                min_child_samples=15,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=-1,
                verbosity=-1,
            )

        cat_mask = None
        if self.n_num_features > 0:
            # Categorical columns follow numeric columns in build_tree_preprocessor's ColumnTransformer
            cat_mask = [False] * self.n_num_features

        return HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit one GBDT instance per seed on the preprocessed training matrix."""
        self.models_ = []
        for seed in self.seeds:
            m = self._build_single(seed)
            m.fit(X, y)
            self.models_.append(m)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the mean prediction across all seeded GBDT estimators."""
        preds = np.column_stack([m.predict(X) for m in self.models_])
        return preds.mean(axis=1)


def eval_log_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> Dict[str, float]:
    """
    Evaluate log1p-scale predictions on both RMSLE/R2 (log scale) and dollar RMSE/MAE.
    """
    y_true_dollar = np.expm1(y_true_log)
    y_pred_dollar = np.maximum(np.expm1(y_pred_log), 0.0)
    return {
        "rmsle": float(root_mean_squared_error(y_true_log, y_pred_log)),
        "rmse_dollar": float(root_mean_squared_error(y_true_dollar, y_pred_dollar)),
        "mae_dollar": float(mean_absolute_error(y_true_dollar, y_pred_dollar)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
    }


def make_model_pipelines(X_sample: pd.DataFrame, random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """
    Construct Ridge, Lasso, Elastic Net, and MultiSeedGBDT full preprocessing+estimator pipelines.
    """
    ridge_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        ("reg", RidgeCV(alphas=np.logspace(-2, 4, 60), store_cv_results=True)),
    ])

    lasso_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        (
            "reg",
            LassoCV(
                alphas=np.logspace(-4.0, -0.5, 35),
                cv=5,
                max_iter=30000,
                tol=1e-3,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    ])

    elastic_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        (
            "reg",
            ElasticNetCV(
                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                alphas=np.logspace(-4.0, -0.5, 30),
                cv=5,
                max_iter=30000,
                tol=1e-3,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    ])

    gbdt_pipe = Pipeline([
        ("prep", build_tree_preprocessor(X_sample)),
        ("reg", MultiSeedGBDT(seeds=SEEDS)),
    ])

    return {
        "Ridge": ridge_pipe,
        "Lasso": lasso_pipe,
        "ElasticNet": elastic_pipe,
        "GBDT": gbdt_pipe,
    }


def _fit_blend_weights(oof_matrix: np.ndarray, y_true_log: np.ndarray) -> np.ndarray:
    """Solve for non-negative simplex weights minimizing RMSE on an OOF prediction matrix."""
    n_models = oof_matrix.shape[1]
    init_w = np.full(n_models, 1.0 / n_models)

    def loss(w: np.ndarray) -> float:
        pred = oof_matrix @ w
        return float(np.mean((y_true_log - pred) ** 2))

    res = minimize(
        loss,
        init_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = res.x if res.success else init_w
    return w / np.sum(w)


def _extract_regularization_diagnostics(
    fitted_models: Dict[str, Pipeline],
) -> Dict[str, Any]:
    """
    Extract optimal penalties, sparsity counts, top coefficients, and CV alpha paths
    from the fitted Ridge, Lasso, and Elastic Net pipelines.
    """
    linear_names = ["Ridge", "Lasso", "ElasticNet"]
    reg_summary: Dict[str, Dict[str, Any]] = {}
    alpha_paths: Dict[str, Dict[str, List[float]]] = {}
    coef_table_rows: List[Dict[str, Any]] = []

    for name in linear_names:
        pipe = fitted_models[name]
        reg = pipe.named_steps["reg"]
        feat_names = pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out()
        coefs = reg.coef_
        nonzero = int(np.sum(np.abs(coefs) > 1e-8))
        total = int(len(coefs))

        info: Dict[str, Any] = {
            "alpha": float(reg.alpha_),
            "l1_ratio": float(getattr(reg, "l1_ratio_", 0.0 if name == "Ridge" else 1.0)),
            "nonzero_features": nonzero,
            "total_features": total,
            "sparsity_pct": float(100.0 * (1.0 - nonzero / max(total, 1))),
        }
        reg_summary[name] = info

        if name == "Ridge":
            # RidgeCV stores LOO squared residuals with shape (n_samples, n_alphas)
            cv_rmse = np.sqrt(np.mean(reg.cv_results_, axis=0))
            alpha_paths[name] = {
                "alphas": [float(a) for a in reg.alphas],
                "cv_rmsle": [float(v) for v in cv_rmse],
            }
        elif name == "Lasso":
            # LassoCV stores mse_path_ with shape (n_alphas, n_folds)
            cv_rmse = np.sqrt(np.mean(reg.mse_path_, axis=1))
            alpha_paths[name] = {
                "alphas": [float(a) for a in reg.alphas_],
                "cv_rmsle": [float(v) for v in cv_rmse],
            }
        elif name == "ElasticNet":
            # ElasticNetCV stores mse_path_ with shape (n_l1_ratio, n_alphas, n_folds)
            l1_list = list(np.atleast_1d(reg.l1_ratio))
            best_idx = l1_list.index(reg.l1_ratio_) if reg.l1_ratio_ in l1_list else 0
            cv_rmse = np.sqrt(np.mean(reg.mse_path_[best_idx], axis=1))
            alpha_paths[name] = {
                "alphas": [float(a) for a in reg.alphas_],
                "cv_rmsle": [float(v) for v in cv_rmse],
            }

        if name == "ElasticNet":
            for fname, coef_val in zip(feat_names, coefs):
                coef_table_rows.append({"feature": str(fname), "coef": float(coef_val), "abs_coef": float(abs(coef_val))})

    coef_df = pd.DataFrame(coef_table_rows).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    return {
        "summary": reg_summary,
        "alpha_paths": alpha_paths,
        "top_coefficients_df": coef_df.head(20),
    }


def run_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[np.ndarray] = None,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Run 5-fold CV for Ridge, Lasso, Elastic Net, GBDT, Weighted Blend, and Ridge Stacking.

    Ensemble weights and stacking meta-learners are evaluated using nested out-of-fold
    validation to avoid optimistic leakage, then refit on full OOF predictions for test inference.
    """
    y_train_log = np.log1p(np.asarray(y_train, dtype=float))
    y_test_log = np.log1p(np.asarray(y_test, dtype=float)) if y_test is not None else None

    base_templates = make_model_pipelines(X_train, random_state=random_state)
    model_names = list(base_templates.keys())

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_splits = list(kf.split(X_train))

    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(X_train)) for m in model_names}
    fold_scores: Dict[str, List[float]] = {m: [] for m in model_names}

    for tr_idx, va_idx in fold_splits:
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train_log[tr_idx], y_train_log[va_idx]

        for m in model_names:
            pipe = clone(base_templates[m])
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_va)
            oof_preds[m][va_idx] = preds
            fold_scores[m].append(float(root_mean_squared_error(y_va, preds)))

    # Nested-OOF evaluation for Weighted Blend and Ridge Stacking so ensemble OOF is strictly leak-free
    oof_matrix = np.column_stack([oof_preds[m] for m in model_names])
    oof_blend = np.zeros(len(X_train))
    oof_stack = np.zeros(len(X_train))
    fold_scores["WeightedBlend"] = []
    fold_scores["RidgeStack"] = []

    for tr_idx, va_idx in fold_splits:
        w_fold = _fit_blend_weights(oof_matrix[tr_idx], y_train_log[tr_idx])
        pred_blend_fold = oof_matrix[va_idx] @ w_fold
        oof_blend[va_idx] = pred_blend_fold
        fold_scores["WeightedBlend"].append(float(root_mean_squared_error(y_train_log[va_idx], pred_blend_fold)))

        stack_meta = RidgeCV(alphas=np.logspace(-2, 3, 40))
        stack_meta.fit(oof_matrix[tr_idx], y_train_log[tr_idx])
        pred_stack_fold = stack_meta.predict(oof_matrix[va_idx])
        oof_stack[va_idx] = pred_stack_fold
        fold_scores["RidgeStack"].append(float(root_mean_squared_error(y_train_log[va_idx], pred_stack_fold)))

    oof_preds["WeightedBlend"] = oof_blend
    oof_preds["RidgeStack"] = oof_stack

    # Fit full-training models, global blend weights, and global stacking meta-learner
    full_models: Dict[str, Pipeline] = {}
    test_preds: Dict[str, np.ndarray] = {}
    for m in model_names:
        pipe = clone(base_templates[m])
        pipe.fit(X_train, y_train_log)
        full_models[m] = pipe
        if X_test is not None and len(X_test) > 0:
            test_preds[m] = pipe.predict(X_test)

    global_blend_weights = _fit_blend_weights(oof_matrix, y_train_log)
    global_stack = RidgeCV(alphas=np.logspace(-2, 3, 40))
    global_stack.fit(oof_matrix, y_train_log)

    if X_test is not None and len(X_test) > 0:
        test_matrix = np.column_stack([test_preds[m] for m in model_names])
        test_preds["WeightedBlend"] = test_matrix @ global_blend_weights
        test_preds["RidgeStack"] = global_stack.predict(test_matrix)

    # Assemble structured metrics table across all models and ensembles
    summary_rows: List[Dict[str, Any]] = []
    for name in model_names + ["WeightedBlend", "RidgeStack"]:
        oof_metrics = eval_log_predictions(y_train_log, oof_preds[name])
        row: Dict[str, Any] = {
            "model": name,
            "oof_rmsle": oof_metrics["rmsle"],
            "oof_fold_std": float(np.std(fold_scores[name])),
            "oof_rmse_dollar": oof_metrics["rmse_dollar"],
            "oof_mae_dollar": oof_metrics["mae_dollar"],
            "oof_r2_log": oof_metrics["r2_log"],
        }
        if y_test_log is not None and name in test_preds:
            t_metrics = eval_log_predictions(y_test_log, test_preds[name])
            row.update({
                "test_rmsle": t_metrics["rmsle"],
                "test_rmse_dollar": t_metrics["rmse_dollar"],
                "test_mae_dollar": t_metrics["mae_dollar"],
                "test_r2_log": t_metrics["r2_log"],
            })
        summary_rows.append(row)

    reg_diag = _extract_regularization_diagnostics(full_models)

    return {
        "metrics_df": pd.DataFrame(summary_rows),
        "oof_preds": oof_preds,
        "test_preds": test_preds,
        "fold_scores": fold_scores,
        "blend_weights": {m: float(w) for m, w in zip(model_names, global_blend_weights)},
        "full_models": full_models,
        "stack_meta": global_stack,
        "regularization": reg_diag,
        "y_train_log": y_train_log,
        "y_test_log": y_test_log,
    }
