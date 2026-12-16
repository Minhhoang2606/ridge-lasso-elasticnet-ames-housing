"""
Fold-isolated scikit-learn preprocessing transformers and pipelines for Ames Housing.

All stateful transformations (neighborhood LotFrontage medians, skewness-based
log1p transforms, imputers, scalers, and encoders) inherit from BaseEstimator and
TransformerMixin so statistics are learned strictly inside each CV training fold.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import NONE_FILL_COLS, ORDINAL_MAPS, ZERO_FILL_COLS


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create domain-engineered housing features, structural missing indicators, and ordinal ranks.

    Deterministic row-wise transformations run identically across splits without
    computing dataset-wide statistics, keeping CV folds strictly isolated.
    """

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None):
        """Stateless fit step returning self for scikit-learn pipeline compatibility."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply domain feature creation, ordinal mapping, and structural missing fills."""
        df = X.copy()

        # Treat MSSubClass as nominal dwelling category rather than continuous integer
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        # Binary presence indicators captured prior to structural missing-value imputation
        if "GarageArea" in df.columns:
            df["HasGarage"] = (df["GarageArea"].fillna(0) > 0).astype(float)
        if "TotalBsmtSF" in df.columns:
            df["HasBsmt"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(float)
        if "PoolArea" in df.columns:
            df["HasPool"] = (df["PoolArea"].fillna(0) > 0).astype(float)
        if "Fireplaces" in df.columns:
            df["HasFireplace"] = (df["Fireplaces"].fillna(0) > 0).astype(float)
        if "2ndFlrSF" in df.columns:
            df["Has2ndFlr"] = (df["2ndFlrSF"].fillna(0) > 0).astype(float)

        # Fill categorical structural absences with "None" and zero-fill missing area/bath counts
        for col in NONE_FILL_COLS:
            if col in df.columns:
                df[col] = df[col].fillna("None").astype(str)

        for col in ZERO_FILL_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Map ordered quality/condition codes to numeric scales; unknown values stay NaN
        for col, mapping in ORDINAL_MAPS.items():
            if col in df.columns:
                df[col] = df[col].astype(str).map(mapping).astype(float)

        # Aggregate floor area, bathrooms, and porch area
        total_bsmt = df["TotalBsmtSF"] if "TotalBsmtSF" in df.columns else 0.0
        first_flr = df["1stFlrSF"] if "1stFlrSF" in df.columns else 0.0
        second_flr = df["2ndFlrSF"] if "2ndFlrSF" in df.columns else 0.0
        df["TotalSF"] = total_bsmt + first_flr + second_flr

        full_bath = df["FullBath"].fillna(0.0) if "FullBath" in df.columns else 0.0
        half_bath = df["HalfBath"].fillna(0.0) if "HalfBath" in df.columns else 0.0
        bsmt_full = df["BsmtFullBath"].fillna(0.0) if "BsmtFullBath" in df.columns else 0.0
        bsmt_half = df["BsmtHalfBath"].fillna(0.0) if "BsmtHalfBath" in df.columns else 0.0
        df["TotalBath"] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half

        porch_cols = [c for c in ("OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF") if c in df.columns]
        if porch_cols:
            df["TotalPorchSF"] = df[porch_cols].fillna(0.0).sum(axis=1)
            df["HasPorch"] = (df["TotalPorchSF"] > 0).astype(float)

        # Temporal age features; keep GarageAge as NaN when GarageYrBlt is missing
        if "YrSold" in df.columns and "YearBuilt" in df.columns:
            df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
            df["YearsSinceRemod"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        if "YearRemodAdd" in df.columns and "YearBuilt" in df.columns:
            df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(float)
        if "YrSold" in df.columns and "GarageYrBlt" in df.columns:
            df["GarageAge"] = np.where(
                df["GarageYrBlt"].notna(),
                np.maximum(df["YrSold"] - df["GarageYrBlt"], 0.0),
                np.nan,
            )

        # Quality-by-size interaction features helpful for linear models
        if "OverallQual" in df.columns and "GrLivArea" in df.columns:
            df["Qual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]
        if "OverallQual" in df.columns:
            df["Qual_x_TotalSF"] = df["OverallQual"] * df["TotalSF"]

        return df


class NeighborhoodLotFrontageImputer(BaseEstimator, TransformerMixin):
    """
    Impute missing LotFrontage using per-Neighborhood training medians with global fallback.

    Medians are computed solely during fit() to prevent cross-split or cross-fold leakage.
    """

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None):
        """Learn neighborhood-level and global LotFrontage medians from training data."""
        if "LotFrontage" in X.columns and "Neighborhood" in X.columns:
            self.global_median_ = float(X["LotFrontage"].median())
            self.neighborhood_medians_ = (
                X.groupby("Neighborhood", observed=True)["LotFrontage"].median().to_dict()
            )
        else:
            self.global_median_ = 0.0
            self.neighborhood_medians_ = {}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fill missing LotFrontage values using learned neighborhood medians."""
        df = X.copy()
        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            mapped = df["Neighborhood"].map(self.neighborhood_medians_)
            df["LotFrontage"] = df["LotFrontage"].fillna(mapped).fillna(self.global_median_)
        return df


class SkewLogTransformer(BaseEstimator, TransformerMixin):
    """
    Apply log1p to non-negative, non-binary numeric features whose absolute skewness exceeds threshold.

    Selected column indices are learned during fit() on the training fold only.
    """

    def __init__(self, skew_threshold: float = 0.75):
        self.skew_threshold = skew_threshold

    def fit(self, X, y: Optional[np.ndarray] = None):
        """Identify non-negative, multi-valued numeric columns exceeding skew_threshold."""
        arr = np.asarray(X, dtype=float)
        self.skewed_indices_: List[int] = []
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            finite = col[np.isfinite(col)]
            if len(finite) < 10:
                continue
            if np.unique(finite).size <= 2:
                continue
            if np.min(finite) < 0:
                continue
            col_skew = abs(float(skew(finite)))
            if np.isfinite(col_skew) and col_skew > self.skew_threshold:
                self.skewed_indices_.append(idx)
        return self

    def transform(self, X):
        """Apply log1p to columns identified during fit()."""
        arr = np.asarray(X, dtype=float).copy()
        for idx in self.skewed_indices_:
            arr[:, idx] = np.log1p(np.maximum(arr[:, idx], 0.0))
        return arr

    def get_feature_names_out(self, input_features=None):
        """Preserve input feature names for downstream coefficient inspection."""
        return np.asarray(input_features) if input_features is not None else None


def infer_engineered_columns(X_sample: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Determine numeric and categorical column names produced after feature engineering.

    Runs deterministic feature engineering on a small sample to capture all generated
    features in consistent order.
    """
    engineered = AmesFeatureEngineer().transform(X_sample.head(10))
    cat_cols = engineered.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in engineered.columns if c not in cat_cols]
    return num_cols, cat_cols


def build_linear_preprocessor(X_sample: pd.DataFrame) -> Pipeline:
    """
    Build a fold-isolated preprocessing pipeline tailored for Ridge, Lasso, and Elastic Net.

    Numerics receive median imputation, fold-fitted log1p skew correction, and StandardScaler;
    categoricals receive most-frequent imputation and dense OneHotEncoder.
    """
    num_cols, cat_cols = infer_engineered_columns(X_sample)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("skew_log", SkewLogTransformer(skew_threshold=0.75)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    col_tx = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("engineer", AmesFeatureEngineer()),
        ("frontage", NeighborhoodLotFrontageImputer()),
        ("columns", col_tx),
    ])


def build_tree_preprocessor(X_sample: pd.DataFrame) -> Pipeline:
    """
    Build a fold-isolated preprocessing pipeline tailored for gradient-boosted trees.

    Preserves numeric NaNs for native missing-value routing and aligns categorical levels
    deterministically via OrdinalEncoder with explicit unknown and missing codes.
    """
    num_cols, cat_cols = infer_engineered_columns(X_sample)

    cat_pipe = Pipeline([
        (
            "ordinal",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            ),
        ),
    ])

    col_tx = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("engineer", AmesFeatureEngineer()),
        ("frontage", NeighborhoodLotFrontageImputer()),
        ("columns", col_tx),
    ])
