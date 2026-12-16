"""
Unit tests verifying schema normalization, fold-isolated preprocessing transformers,
feature engineering invariants, and stratified train/holdout partitioning.
"""

import unittest

import numpy as np
import pandas as pd

from src.data_loader import _stratified_price_split, standardize_ames_columns
from src.preprocessing import (
    AmesFeatureEngineer,
    NeighborhoodLotFrontageImputer,
    SkewLogTransformer,
    build_linear_preprocessor,
    build_tree_preprocessor,
)


def _make_sample_ames_rows() -> pd.DataFrame:
    """Create minimal synthetic Ames-like rows exercising engineered features and missingness."""
    rows = []
    for i in range(12):
        rows.append({
            "MSSubClass": 20 if i % 2 == 0 else 60,
            "Neighborhood": "CollgCr" if i < 6 else "NAmes",
            "LotFrontage": 60.0 + i * 2.0 if i % 3 != 0 else np.nan,
            "LotArea": 8000.0 + i * 500.0,
            "OverallQual": 5 + (i % 4),
            "OverallCond": 5,
            "YearBuilt": 1990 + i,
            "YearRemodAdd": 1990 + i + (5 if i % 2 == 0 else 0),
            "YrSold": 2008,
            "GarageYrBlt": 1990.0 + i if i % 4 != 0 else np.nan,
            "GarageType": "Attchd" if i % 4 != 0 else np.nan,
            "GarageArea": 400.0 + i * 10.0 if i % 4 != 0 else np.nan,
            "GarageCars": 2.0 if i % 4 != 0 else np.nan,
            "TotalBsmtSF": 900.0 + i * 30.0,
            "1stFlrSF": 1000.0 + i * 25.0,
            "2ndFlrSF": 0.0 if i % 2 == 0 else 500.0,
            "GrLivArea": 1000.0 + i * 25.0 + (0.0 if i % 2 == 0 else 500.0),
            "FullBath": 2,
            "HalfBath": 0 if i % 2 == 0 else 1,
            "BsmtFullBath": 1.0,
            "BsmtHalfBath": 0.0,
            "OpenPorchSF": 20.0 * i,
            "WoodDeckSF": 100.0 if i % 3 == 0 else 0.0,
            "PoolArea": 0.0,
            "Fireplaces": 1 if i % 2 == 1 else 0,
            "ExterQual": "Gd" if i % 2 == 0 else "TA",
            "KitchenQual": "Ex" if i == 0 else "TA",
        })
    return pd.DataFrame(rows)


class TestAmesPipeline(unittest.TestCase):
    """Test core data normalization, transformer isolation, and preprocessing contracts."""

    def test_standardize_ames_columns_drops_ids_and_normalizes_names(self) -> None:
        raw = pd.DataFrame({
            "Order": [1, 2],
            "PID": [101, 102],
            "1st Flr SF": [900, 1100],
            "MS Zoning/Type": ["RL", "RM"],
            "SalePrice": [150000, 180000],
        })
        cleaned = standardize_ames_columns(raw)
        self.assertNotIn("Order", cleaned.columns)
        self.assertNotIn("PID", cleaned.columns)
        self.assertIn("1stFlrSF", cleaned.columns)
        self.assertIn("MSZoningType", cleaned.columns)
        self.assertEqual(list(cleaned["SalePrice"]), [150000, 180000])

    def test_feature_engineer_creates_domain_features_and_preserves_missing_garage_age(self) -> None:
        df = _make_sample_ames_rows()
        out = AmesFeatureEngineer().fit_transform(df)

        self.assertEqual(out["MSSubClass"].dtype, object)
        self.assertEqual(out["MSSubClass"].iloc[0], "20")

        expected_cols = {
            "HasGarage", "HasBsmt", "HasPool", "HasFireplace", "Has2ndFlr",
            "TotalSF", "TotalBath", "TotalPorchSF", "HasPorch",
            "HouseAge", "YearsSinceRemod", "IsRemodeled", "GarageAge",
            "Qual_x_GrLivArea", "Qual_x_TotalSF",
        }
        self.assertTrue(expected_cols.issubset(out.columns))

        # Row 0 has missing GarageYrBlt -> GarageAge must remain NaN, HasGarage == 0, GarageType == "None"
        self.assertTrue(np.isnan(out.loc[0, "GarageAge"]))
        self.assertEqual(out.loc[0, "HasGarage"], 0.0)
        self.assertEqual(out.loc[0, "GarageType"], "None")

        # Ordinal quality codes map to float ranks (Ex -> 5.0, Gd -> 4.0)
        self.assertEqual(out.loc[0, "KitchenQual"], 5.0)
        self.assertEqual(out.loc[0, "ExterQual"], 4.0)

        # Aggregate check: TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF
        self.assertAlmostEqual(
            out.loc[1, "TotalSF"],
            out.loc[1, "TotalBsmtSF"] + out.loc[1, "1stFlrSF"] + out.loc[1, "2ndFlrSF"],
        )

    def test_lot_frontage_imputer_is_fold_isolated(self) -> None:
        train_df = pd.DataFrame({
            "Neighborhood": ["CollgCr", "CollgCr", "OldTown", "OldTown"],
            "LotFrontage": [60.0, 80.0, 40.0, 50.0],
        })
        test_df = pd.DataFrame({
            "Neighborhood": ["CollgCr", "UnseenNb", "OldTown"],
            "LotFrontage": [np.nan, np.nan, 999.0],
        })

        imp = NeighborhoodLotFrontageImputer().fit(train_df)
        transformed = imp.transform(test_df)

        # Training CollgCr median = 70.0; unseen neighborhood falls back to train global median = 55.0
        self.assertAlmostEqual(transformed.loc[0, "LotFrontage"], 70.0)
        self.assertAlmostEqual(transformed.loc[1, "LotFrontage"], 55.0)
        self.assertAlmostEqual(transformed.loc[2, "LotFrontage"], 999.0)

    def test_skew_log_transformer_skips_binary_and_negative_columns(self) -> None:
        # Construct 20 samples so scipy.stats.skew threshold logic activates reliably
        skewed_pos = np.concatenate([np.ones(18), np.array([50.0, 100.0])])
        binary_col = np.array([0.0] * 18 + [1.0, 1.0])
        neg_col = np.array([-5.0] * 2 + [0.0] * 18)
        X = np.column_stack([skewed_pos, binary_col, neg_col])

        tx = SkewLogTransformer(skew_threshold=0.75).fit(X)
        self.assertEqual(tx.skewed_indices_, [0])

        out = tx.transform(X)
        np.testing.assert_allclose(out[:, 0], np.log1p(skewed_pos))
        np.testing.assert_allclose(out[:, 1], binary_col)
        np.testing.assert_allclose(out[:, 2], neg_col)

    def test_linear_and_tree_preprocessors_handle_unseen_categories_and_nans(self) -> None:
        train_df = _make_sample_ames_rows()
        test_df = train_df.iloc[[0, 1]].copy()
        test_df.loc[test_df.index[0], "Neighborhood"] = "BrandNewNeighborhood"
        test_df.loc[test_df.index[0], "GarageYrBlt"] = np.nan

        lin_prep = build_linear_preprocessor(train_df).fit(train_df)
        X_lin = lin_prep.transform(test_df)
        self.assertTrue(np.isfinite(X_lin).all())

        tree_prep = build_tree_preprocessor(train_df).fit(train_df)
        X_tree = tree_prep.transform(test_df)
        feat_names = tree_prep.named_steps["columns"].get_feature_names_out()
        nb_idx = list(feat_names).index("cat__Neighborhood")
        gage_idx = list(feat_names).index("num__GarageAge")

        # Unseen category receives explicit unknown_value=-1; GarageAge retains NaN for GBDT splits
        self.assertEqual(X_tree[0, nb_idx], -1.0)
        self.assertTrue(np.isnan(X_tree[0, gage_idx]))

    def test_stratified_price_split_is_disjoint_and_balanced(self) -> None:
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            "RowId": np.arange(100),
            "SalePrice": np.linspace(80000, 450000, 100) + rng.normal(0, 5000, 100),
        })
        tr, te = _stratified_price_split(df, train_ratio=0.80, random_state=42)

        self.assertEqual(len(tr) + len(te), len(df))
        self.assertEqual(len(tr), 80)
        self.assertEqual(len(te), 20)
        self.assertTrue(set(tr["RowId"]).isdisjoint(set(te["RowId"])))
        self.assertLess(abs(tr["SalePrice"].median() - te["SalePrice"].median()), 25000)


if __name__ == "__main__":
    unittest.main()
