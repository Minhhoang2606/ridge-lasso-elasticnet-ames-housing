"""
Ames Housing Regularized Regression Package.

Provides schema standardization, stratified train/holdout loading, fold-isolated
preprocessing, Ridge/Lasso/Elastic Net/GBDT benchmarking, nested ensembling,
and holdout residual and outlier diagnostics.
"""

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    HAS_LIGHTGBM,
    N_SPLITS,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    SEEDS,
    TARGET,
)
from src.data_loader import DatasetBundle, audit_train_test_split, load_dataset
from src.diagnostics import run_holdout_diagnostics
from src.models import run_cv_benchmark
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "FIGURES_DIR",
    "OUTPUTS_DIR",
    "TARGET",
    "RANDOM_STATE",
    "N_SPLITS",
    "SEEDS",
    "HAS_LIGHTGBM",
    "DatasetBundle",
    "load_dataset",
    "audit_train_test_split",
    "build_linear_preprocessor",
    "build_tree_preprocessor",
    "run_cv_benchmark",
    "run_holdout_diagnostics",
]
