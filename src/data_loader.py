"""
Dataset loading, schema standardization, stratified splitting, and split-balance diagnostics.

Loads the Ames Housing dataset (Ames_Housing_Data.csv or AmesHousing.csv), normalizes
column names, creates a price-decile stratified 80/20 train/holdout split, and audits
split balance via structural duplicate checks, adversarial validation, and KS tests.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from src.config import (
    DATA_DIR,
    IMPORTANT_NUMERIC_FEATURES,
    N_SPLITS,
    RANDOM_STATE,
    TARGET,
    to_project_relative,
)


@dataclass
class DatasetBundle:
    """Container holding the standardized Ames dataset and its stratified train/test splits."""

    dataset_path: str
    full_df: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: List[str]


def standardize_ames_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize Ames Housing column names and remove non-predictive identifiers.

    Drops Order and PID if present and strips whitespace and slashes so all downstream
    transformers operate on consistent camel-case feature names.
    """
    out = df.copy()
    drop_id_cols = [c for c in ("Order", "PID") if c in out.columns]
    if drop_id_cols:
        out = out.drop(columns=drop_id_cols)

    out.columns = [c.replace(" ", "").replace("/", "") for c in out.columns]
    return out


def _stratified_price_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into disjoint train/test partitions stratified by target price deciles."""
    rng = np.random.default_rng(random_state)
    bins = pd.qcut(df[TARGET], q=10, labels=False, duplicates="drop")
    train_indices: List[int] = []
    test_indices: List[int] = []

    for _, group in df.groupby(bins, observed=True):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        cut = int(round(train_ratio * len(idx)))
        train_indices.extend(idx[:cut].tolist())
        test_indices.extend(idx[cut:].tolist())

    train_df = df.loc[sorted(train_indices)].reset_index(drop=True)
    test_df = df.loc[sorted(test_indices)].reset_index(drop=True)
    return train_df, test_df


def load_dataset(train_ratio: float = 0.80, random_state: int = RANDOM_STATE) -> DatasetBundle:
    """
    Load the local Ames Housing CSV, standardize columns, and create an 80/20 stratified split.
    """
    candidates = [DATA_DIR / "Ames_Housing_Data.csv", DATA_DIR / "AmesHousing.csv"]
    dataset_path = next((p for p in candidates if p.exists()), None)
    if dataset_path is None:
        raise FileNotFoundError(
            f"No Ames Housing CSV found in {DATA_DIR}. Expected Ames_Housing_Data.csv or AmesHousing.csv."
        )

    full_df = standardize_ames_columns(pd.read_csv(dataset_path))
    feature_cols = [c for c in full_df.columns if c != TARGET]
    train_df, test_df = _stratified_price_split(
        full_df, train_ratio=train_ratio, random_state=random_state
    )

    return DatasetBundle(
        dataset_path=to_project_relative(dataset_path),
        full_df=full_df,
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )


def _row_signature(df: pd.DataFrame, key_cols: List[str]) -> pd.Series:
    """Build deterministic string signatures across key structural features for duplicate checks."""
    sub = df[key_cols].fillna("__NA__").astype(str)
    return sub.agg("|".join, axis=1)


def _adversarial_auc(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    feature_cols: List[str],
    n_splits: int = N_SPLITS,
) -> float:
    """Compute 5-fold adversarial validation ROC-AUC measuring covariate balance across splits."""
    X_a = df_a[feature_cols].copy()
    X_b = df_b[feature_cols].copy()
    X = pd.concat([X_a, X_b], axis=0, ignore_index=True)
    y = np.concatenate([np.zeros(len(X_a), dtype=int), np.ones(len(X_b), dtype=int)])

    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if cat_cols:
        # Preserve genuine missing values as np.nan while ensuring non-null entries are strings
        for col in cat_cols:
            s = X[col].astype("object")
            X[col] = s.where(s.isna(), s.astype(str))

    # Encode categoricals strictly within each CV fold to keep adversarial ROC-AUC unbiased
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X))
    for tr_idx, va_idx in skf.split(X, y):
        X_tr = X.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()
        if cat_cols:
            enc = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            )
            X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols])
            X_va[cat_cols] = enc.transform(X_va[cat_cols])

        clf = HistGradientBoostingClassifier(
            max_depth=4, max_iter=150, learning_rate=0.05, random_state=RANDOM_STATE
        )
        clf.fit(X_tr, y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_va)[:, 1]

    return float(roc_auc_score(y, oof))


def audit_train_test_split(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, object]:
    """
    Audit duplicate rows, train-vs-test structural signature overlap, and covariate balance.

    Evaluates exact duplicate rows in full_df, structural matches across splits, 5-fold
    adversarial validation ROC-AUC, and two-sample KS statistics on key numeric features.
    """
    key_cols = [
        c
        for c in ("Neighborhood", "YearBuilt", "YearRemodAdd", "LotArea", "GrLivArea", "TotalBsmtSF", "OverallQual")
        if c in feature_cols
    ]

    duplicate_rows_in_full = int(full_df[feature_cols].duplicated().sum())
    train_sigs = set(_row_signature(train_df, key_cols))
    test_sigs = _row_signature(test_df, key_cols)
    signature_overlap = int(test_sigs.isin(train_sigs).sum())

    adv_auc = _adversarial_auc(train_df, test_df, feature_cols)

    ks_results: Dict[str, Dict[str, float]] = {}
    for col in IMPORTANT_NUMERIC_FEATURES:
        if col in train_df.columns and col in test_df.columns:
            tr_vals = train_df[col].dropna().to_numpy()
            te_vals = test_df[col].dropna().to_numpy()
            stat, pval = ks_2samp(tr_vals, te_vals)
            ks_results[col] = {"ks_stat": float(stat), "p_value": float(pval)}

    return {
        "duplicate_rows_in_full": duplicate_rows_in_full,
        "signature_overlap_train_test": signature_overlap,
        "adv_auc_train_vs_test": adv_auc,
        "ks_train_vs_test": ks_results,
    }
