# Ridge, Lasso & Elastic Net Regression on Ames Housing: A Complete End-to-End Guide

*A reproducible walkthrough of Ridge, Lasso, Elastic Net, gradient boosting, nested ensembling, and holdout residual & outlier diagnostics on the Ames Housing Dataset (`2,930` residential sales, `79` features).*

---

## Drafting Progress Tracker

| Section | Title | Status | Key Artifacts / Figures |
| :--- | :--- | :--- | :--- |
| **1** | Introduction, Motivation & Project Architecture | `Drafted` | `main.py`, `src/config.py`, `ames_regularized_regression.ipynb` |
| **2** | Dataset Overview, Stratified Splitting & Split Audit | `Drafted` | `src/data_loader.py`, `figures/00_saleprice_skew_transform.png`, `figures/00b_collinearity_and_skewness.png`, `figures/00c_high_leverage_outliers.png`, `figures/01_target_distribution.png`, `figures/02_feature_distributions.png` |
| **3** | Domain Feature Engineering & Fold-Isolated Preprocessing | `Drafted` | `src/preprocessing.py` |
| **4** | Regularized Linear Models Deep Dive: Ridge, Lasso & Elastic Net | `Drafted` | `src/models.py`, `figures/04_regularization_analysis.png` |
| **5** | Benchmarking Against GBDT & Nested Ensembling | `Drafted` | `src/models.py`, `figures/03_model_cv_comparison.png`, `figures/03b_ensemble_diversity_and_weights.png` |
| **6** | Holdout Residual Diagnostics & Outlier Sensitivity Analysis | `Drafted` | `src/diagnostics.py`, `figures/05_holdout_diagnostics.png`, `figures/06_tier_and_outlier_sensitivity.png` |
| **7** | Prediction Verification, Limitations & Next Steps | `Drafted` | `main.py`, `outputs/holdout_predictions.csv` |

---

## 1. Introduction, Motivation & Project Architecture

Predicting residential property prices on real-world tabular data requires more than calling `.fit()` on a single regressor. Datasets like the [**Ames Housing Dataset**](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset) ($N = 2{,}930$, `79` predictors) combine heavily skewed target values, collinear square-footage measurements, high-cardinality neighborhood categories, structural missingness (such as homes without garages or basements), and high-leverage outliers.

In this project, we build a complete, modular regression pipeline in Python using `scikit-learn` (with optional `lightgbm` support) that brings together **Ridge ($L_2$)**, **Lasso ($L_1$)**, and **Elastic Net ($L_1 + L_2$)** alongside multi-seed gradient boosting, nested out-of-fold ensembling, and holdout residual and outlier diagnostics. Rather than treating linear models and tree models separately, we evaluate them under an identical validation protocol and combine their complementary strengths.

### What You Will Learn & Build

| Stage | Core Practice Covered |
| :--- | :--- |
| **1. Data & Split Audit** | Column normalization (`standardize_ames_columns`), price-decile stratified 80/20 splitting (`load_dataset`), duplicate signature checks, 5-fold Adversarial Validation ROC-AUC, and two-sample KS diagnostics |
| **2. Feature Engineering & Preprocessing** | Custom `scikit-learn` transformers (`AmesFeatureEngineer`, `NeighborhoodLotFrontageImputer`, `SkewLogTransformer`) fit strictly inside each CV fold, plus tailored linear vs. tree preprocessors |
| **3. Regularized Linear Models** | Systematic comparison of **Ridge**, **Lasso**, and **Elastic Net** in `log1p(SalePrice)` space, including `alpha` / `l1_ratio` tuning, feature sparsity (`266` vs. `132` vs. `129` active features), and coefficient interpretation |
| **4. Multi-Seed GBDT & Nested Ensembling** | Seed-averaged gradient boosting (`HistGradientBoostingRegressor` / `LGBMRegressor`) combined with linear models via nested-OOF simplex blending (`WeightedBlend`) and `RidgeCV` stacking (`RidgeStack`) |
| **5. Holdout Diagnostics & Outlier Sensitivity** | Residual normality and heteroscedasticity checks, error breakdown across `SalePrice` quartiles, and training-only sensitivity testing on extreme `GrLivArea > 4,000` `Partial`-sale anomalies |
| **6. Output Verification & Persistence** | Automated row-count, finiteness, positivity, and quantile sanity assertions before exporting `holdout_predictions.csv` and `experiment_summary.json` |

### Why Pair Ridge, Lasso, and Elastic Net with GBDT?

On structured real-estate data, regularized linear models are not merely fast baselines—they contribute distinct inductive bias that strengthens an ensemble alongside gradient-boosted trees:

- **Collinearity & High Dimensionality**: After domain feature engineering and one-hot encoding, the linear feature matrix expands to **266 features** containing strongly correlated continuous measurements (`GrLivArea`, `TotalSF`, `1stFlrSF`, `OverallQual`, `Qual_x_TotalSF`) alongside sparse neighborhood and exterior indicators.
- **Complementary Regularization Mechanics**: Working in `log1p(SalePrice)` space, **Ridge ($L_2$)** shrinks correlated coefficients smoothly without dropping any signals, **Lasso ($L_1$)** performs embedded feature selection by zeroing out redundant dummy columns and weak interactions, and **Elastic Net ($L_1 + L_2$)** stabilizes grouped correlated predictors while keeping the model sparse.
- **Smooth Extrapolation Meets Non-Linear Splits**: Tree ensembles (`LGBMRegressor` or `HistGradientBoostingRegressor`) excel at threshold interactions and non-linearities, but their piecewise-constant leaf predictions plateau at the edges of the training range. Blending them with regularized linear models yields smoother extrapolation and consistently lower out-of-fold RMSLE than either model family alone.
- **Why `HistGradientBoostingRegressor` (with optional `LGBMRegressor`) Instead of `XGBoost` / `CatBoost`?**: Scikit-learn's `HistGradientBoostingRegressor` implements the same histogram-binning architecture used by LightGBM and `XGBRegressor(tree_method="hist")`—supporting native `NaN` split routing (preserving un-imputed `GarageAge`), $L_2$ leaf regularization, and built-in early stopping—with **zero extra C++/OpenMP dependencies**, keeping the project cleanly reproducible with pure `scikit-learn`. On a `2,343`-row dataset, the primary ensemble gain comes from *cross-family diversity* (pairing trees with Ridge/Lasso/Elastic Net at residual correlation `~0.82`), whereas swapping GBDT implementations typically shifts single-model RMSLE by only ~`0.001–0.002`. *(Where extra regularization knobs like `subsample`, `colsample_bytree`, or ordered categorical encoding matter—such as larger datasets—`MultiSeedGBDT` swaps in `LGBMRegressor` automatically and can be extended to `XGBoost`/`CatBoost` trivially.)*

### Repository Architecture

`main.py` orchestrates the modular `src/` package on `data/Ames_Housing_Data.csv` (`2,930` rows × `81` columns), and `ames_regularized_regression.ipynb` provides an interactive walkthrough with inline tables and figures:

```text
data/Ames_Housing_Data.csv
   │
   ▼
src/config.py ──▶ src/data_loader.py ──▶ src/preprocessing.py ──▶ src/models.py ──▶ src/diagnostics.py
                        │                                               │                   │
                        └──────────────────────────▶ src/visualization.py ◀─────────────────┘
                                                             │
                                                             ▼
                                     figures/*.png  &  outputs/{holdout_predictions.csv, experiment_summary.json}
```

### Environment Setup & Reproducibility

Core dependencies are declared in [`requirements.txt`](requirements.txt):

- `numpy` & `pandas` — numerical arrays and tabular data handling
- `scikit-learn` — custom transformers, `ColumnTransformer`, `Pipeline`, `RidgeCV`, `LassoCV`, `ElasticNetCV`, and `HistGradientBoostingRegressor`
- `scipy` — Sequential Least Squares Programming (SLSQP) constrained simplex optimization, two-sample KS tests, skewness, Pearson correlation, and Shapiro–Wilk diagnostics
- `matplotlib` & `seaborn` — diagnostic visualizations saved under `figures/`
- `nbformat` & `jupyter` — programmatic notebook verification and execution
- `lightgbm` & `optuna` *(optional)* — automatically detected if installed

Install the dependencies and run the full pipeline:

```bash
pip install -r requirements.txt
python main.py
```

All cross-validation splits and estimators use fixed seeds declared in `src/config.py` (`RANDOM_STATE = 42`, `N_SPLITS = 5`, `SEEDS = [42, 2024, 777]`), ensuring every table, figure, and JSON summary metric in the following sections is fully reproducible.

---

## 2. Dataset Overview, Stratified Splitting & Split Audit

Before writing preprocessing code or auditing distribution shifts, readers need a clear mental model of what the dataset contains, what drives home values in Ames, Iowa, and which structural quirks motivate our modeling choices.

### Dataset Overview & Target Characteristics

Our foundation is Dean De Cock's **Ames Housing Dataset** (`data/Ames_Housing_Data.csv`), a comprehensive real-estate dataset covering **2,930 residential property sales** in Ames, Iowa between **2006 and 2010** (`YrSold`), spanning **28 neighborhoods** and homes constructed between **1872 and 2010** (`YearBuilt`).

The raw CSV contains **2,930 rows × 81 columns**:
- **1 identifier column**: `PID` (parcel ID—dropped alongside `Order` if present so models never memorize row identifiers).
- **1 continuous target**: `SalePrice` (final sale price in USD).
- **79 explanatory features**: **36 numeric** (`25` integer + `11` float) and **43 categorical/object** predictors describing lot geometry, neighborhood, construction era, quality ratings, square footage, and amenities.

Examining `SalePrice` across all `2,930` transactions immediately reveals strong right skewness:

| Metric | Value (`SalePrice` in USD) |
| :--- | :---: |
| **Count** | `2,930` |
| **Mean / Std** | \$180,796 / \$79,887 |
| **Min / Max** | \$12,789 / \$755,000 |
| **25th / 50th (Median) / 75th Pct** | \$129,500 / \$160,000 / \$213,500 |
| **5th / 95th Pct** | \$87,500 / \$335,000 |
| **Skewness (Raw vs. `log1p`)** | **`1.7435`** → **`-0.0148`** |

Applying `np.log1p(SalePrice)` reduces target skewness from `1.7435` to `-0.0148`—nearly symmetric. Modeling on the `log1p` scale both stabilizes error variance across affordable and luxury homes for linear models and aligns optimization directly with Root Mean Squared Logarithmic Error (**RMSLE**).

![Raw vs. log1p(SalePrice) Distribution and Q-Q Diagnostics](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/00_saleprice_skew_transform.png)

As the 2×2 diagnostic chart above illustrates, raw `SalePrice` exhibits a pronounced right tail stretching past \$750k—pulling the mean (\$180.8k) noticeably above the median (\$160.0k)—and curves sharply upward away from the diagonal in the Normal Q-Q plot. Under `log1p(SalePrice)`, the mean (`12.021`) and median (`11.983`) converge, the histogram tracks the fitted Normal PDF closely, and the Q-Q points align tightly along the reference line across the bulk of the market.

### Feature Taxonomy (79 Predictors Grouped by Domain)

Rather than treating 79 columns as an opaque table, it helps to group them into six domain categories (shown using standardized camel-case names):

| Domain Group (Count) | Representative Features | Key Scales / Cardinalities & Modeling Notes |
| :--- | :--- | :--- |
| **1. Location & Lot Geometry (12)** | `Neighborhood`, `MSZoning`, `Condition1`, `Condition2`, `LotFrontage`, `LotArea`, `Street`, `Alley`, `LotShape`, `LandContour`, `LotConfig`, `LandSlope` | `28` neighborhoods; `LotArea` ranges broadly (`1,300–215,245 sq ft`+); `Alley` is `93.2%` absent (`None`) |
| **2. Dwelling Type, Exterior & Era (12)** | `MSSubClass`, `BldgType`, `HouseStyle`, `YearBuilt`, `YearRemodAdd`, `RoofStyle`, `RoofMatl`, `Exterior1st`, `Exterior2nd`, `MasVnrType`, `MasVnrArea`, `Foundation` | `MSSubClass` is integer-coded (`20–190`) but represents **nominal** dwelling styles—must be cast to categorical |
| **3. Core Quality & Condition Scales (6)** | `OverallQual`, `OverallCond`, `ExterQual`, `ExterCond`, `KitchenQual`, `Functional` | `OverallQual` (`1–10`) and `OverallCond` (`1–9`) are integer ratings; **20** text scales across the full dataset map to ordered ranks in `ORDINAL_MAPS` |
| **4. Living Area, Rooms & Comfort (15)** | `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF`, `GrLivArea`, `FullBath`, `HalfBath`, `BedroomAbvGr`, `KitchenAbvGr`, `TotRmsAbvGrd`, `Fireplaces`, `FireplaceQu`, `Heating`, `HeatingQC`, `CentralAir`, `Electrical` | `GrLivArea` (`334–5,642 sq ft`, median `1,442`) captures above-grade living area; `BedroomAbvGr`/`KitchenAbvGr` align to `Bedroom`/`Kitchen` in competition splits |
| **5. Basement & Garage Amenities (19)** | `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinSF1`, `BsmtFinType2`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `GarageType`, `GarageYrBlt`, `GarageFinish`, `GarageCars`, `GarageArea`, `GarageQual`, `GarageCond`, `PavedDrive` | Missing `Bsmt*` (~`2.7–2.8%`) and `Garage*` (`5.4%`) indicate absence of a basement or garage rather than unknown values |
| **6. Outdoor Amenities, Utilities & Transaction (15)** | `WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `PoolArea`, `PoolQC`, `Fence`, `MiscFeature`, `MiscVal`, `Utilities`, `MoSold`, `YrSold`, `SaleType`, `SaleCondition` | `PoolQC` (`99.6%` NaN), `MiscFeature` (`96.4%` NaN), and `Fence` (`80.5%` NaN) reflect structural absences; `SaleCondition` flags non-standard sales (`Abnorml`, `Partial`) |

### Key Data Characteristics Driving Downstream Modeling

Three empirical properties of Ames Housing directly shape the preprocessing and modeling pipeline in Sections 3–5:

1. **Structural Absence vs. True Missingness**: Across the raw dataset, **27 of 81 columns** contain missing values (`15,749` cells total), yet most `NaN`s are **meaningful absences** rather than missing measurements (`PoolQC`: `99.6%`, `MiscFeature`: `96.4%`, `Alley`: `93.2%`, `Fence`: `80.5%`, `MasVnrType`: `60.6%`, `FireplaceQu`: `48.5%`, `Garage*`: `5.4%`, `Bsmt*`: `2.7–2.8%`). Only **`LotFrontage` (`490` rows, `16.7%`)** and **`Electrical` (`1` row)** represent true missing values requiring statistical imputation.
2. **Skewness & Multicollinearity Among Top Predictors**: Several highest-signal square-footage features exhibit heavy right skew, and closely related predictors move together (`GarageCars` vs. `GarageArea`, `TotalBsmtSF` vs. `1stFlrSF`, `YearBuilt` vs. `GarageYrBlt`). This collinearity is precisely why **Ridge**, **Lasso**, and **Elastic Net** behave differently on feature selection and coefficient shrinkage:

| Top Numeric Feature | Corr. with `SalePrice` | Corr. with `log1p(SalePrice)` | Raw Skewness | Modeling Implication |
| :--- | :---: | :---: | :---: | :--- |
| `OverallQual` | `0.7993` | `0.8256` | `0.19` | Strongest single predictor; anchors quality × area interactions |
| `GrLivArea` | `0.7068` | `0.6959` | `1.27` | High positive skew (> `0.75`); benefits from `log1p` transform |
| `GarageCars` | `0.6479` | `0.6753` | `-0.22` | Strongly collinear with `GarageArea` |
| `GarageArea` | `0.6404` | `0.6511` | `0.24` | Captures continuous garage capacity alongside `GarageCars` |
| `TotalBsmtSF` | `0.6323` | `0.6251` | `1.16` | High positive skew; sums `BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF` |
| `YearBuilt` | `0.5584` | `0.6155` | `-0.60` | Stronger linear relationship on `log1p(SalePrice)` scale |
| `1stFlrSF` | `0.6217` | `0.6026` | `1.47` | High positive skew; overlaps with `TotalBsmtSF` & `GrLivArea` |
| `YearRemodAdd` | `0.5330` | `0.5862` | `-0.45` | Captures renovations (`HouseAge` vs. `YearsSinceRemod`) |
| `GarageYrBlt` | `0.5270` | `0.5805` | `-0.38` | Missing for `159` no-garage homes (`5.4%`); must not be zero-filled |
| `FullBath` | `0.5456` | `0.5773` | `0.17` | Combines with half/basement baths into `TotalBath` |

![Top Predictor Collinearity Heatmap and Feature Skewness](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/00b_collinearity_and_skewness.png)

As the correlation heatmap shows, strong multicollinearity clusters exist across the top predictors—most notably `GarageCars`–`GarageArea` ($r = 0.89$), `YearBuilt`–`GarageYrBlt` ($r = 0.83$), and `TotalBsmtSF`–`1stFlrSF` ($r = 0.80$). On the right, `1stFlrSF` (`+1.47`), `GrLivArea` (`+1.27`), and `TotalBsmtSF` (`+1.16`) all cross the `±0.75` threshold used by `SkewLogTransformer`, directly motivating `log1p` feature correction alongside $L_2$/$L_1$ regularization.

3. **High-Leverage Outliers**: Five houses exceed `4,000 sq ft` of above-grade living area (`GrLivArea`). Two (`4,316` and `4,476 sq ft`) sold at luxury prices (**\$755,000** and **\$745,000**), whereas three **`Partial`-sale** properties (`4,676`, `5,095`, and `5,642 sq ft`, all `OverallQual = 10`) sold for just **\$184,750, \$183,850, and \$160,000**. These extreme leverage points explain why regularized regression and outlier-resistant calibrators (such as Huber regression or regularized splines) outperform unregularized OLS.

![High-Leverage GrLivArea Outliers in Raw and log1p Space](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/00c_high_leverage_outliers.png)

Plotting the `GrLivArea > 4,000` homes makes that leverage effect immediately visible: on the raw dollar scale (left), the three `Partial`-sale anomalies pull the unregularized OLS trendline noticeably downward away from the upper-end luxury cluster. Transforming the target to `log1p(SalePrice)` (right) brings the two luxury mansions directly onto the linear trend while cleanly isolating the three `Partial`-sale outliers.

---

### Data Loading, Column Cleaning & Stratified 80/20 Split

`src/data_loader.py` handles CSV ingestion, column cleanup, and price-stratified splitting cleanly inside `DatasetBundle`:

1. **`standardize_ames_columns(df)`**: Drops non-predictive identifiers (`Order`, `PID`) if present and strips spaces and slashes (`MS SubClass` → `MSSubClass`, `Year Remod/Add` → `YearRemodAdd`) so downstream transformers reference consistent camel-case names.
2. **Price-Decile Stratified 80/20 Splitting (`_stratified_price_split()` via `load_dataset()`)**: Loads `data/Ames_Housing_Data.csv` (`2,930` rows × `80` standardized columns: `79` features + `SalePrice`) and creates balanced `train_df` (`2,343` rows) and `test_df` (`587` rows) partitions. Because `SalePrice` is continuous, we cannot stratify on exact class labels directly; instead, `_stratified_price_split()` buckets homes into **10 equal-sized price deciles** using `pd.qcut(df["SalePrice"], q=10, labels=False)`, shuffles indices inside each decile with `RANDOM_STATE = 42`, and allocates `80%` train / `20%` holdout test within every decile. That guarantees identical proportions of budget, mid-range, and luxury properties across both sets—and because key predictors like `OverallQual`, `GrLivArea`, and `Neighborhood` correlate with price, it keeps feature distributions balanced as well.

```python
# Normalize Ames column names and split 80/20 stratified across 10 SalePrice deciles
# so budget, mid-range, and luxury homes appear in equal proportions in train and holdout.
def standardize_ames_columns(df: pd.DataFrame) -> pd.DataFrame:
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
    rng = np.random.default_rng(random_state)
    bins = pd.qcut(df[TARGET], q=10, labels=False, duplicates="drop")
    train_indices, test_indices = [], []

    for _, group in df.groupby(bins, observed=True):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        cut = int(round(train_ratio * len(idx)))
        train_indices.extend(idx[:cut].tolist())
        test_indices.extend(idx[cut:].tolist())

    return (
        df.loc[sorted(train_indices)].reset_index(drop=True),
        df.loc[sorted(test_indices)].reset_index(drop=True),
    )
```

### Train vs. Holdout Test Split Audit (`audit_train_test_split`)

Before fitting any models, `audit_train_test_split()` verifies that the 80/20 stratified split is balanced and free of covariate distortion:

```python
# Load Ames Housing dataset, create 80/20 stratified split, and run balance diagnostics.
bundle = load_dataset()
audit = audit_train_test_split(
    bundle.full_df, bundle.train_df, bundle.test_df, bundle.feature_cols
)
```

**Observed Output:**

```text
=== Dataset Loaded: data/Ames_Housing_Data.csv ===
GBDT Backend: HistGradientBoostingRegressor
Shapes -> full=(2930, 80), train=(2343, 80), test=(587, 80), features=79

=== Split Balance & Overlap Audit ===
Exact duplicates in full: 2 | Train/Test structural signature overlap: 12
Adversarial Validation AUC (Train vs Holdout Test): 0.4911
```

1. **Duplicate & Structural Signature Check**: Scanning all `79` feature columns finds **2** exact duplicate feature rows in the raw dataset and **12** structural signature matches across `Neighborhood`, `YearBuilt`, `YearRemodAdd`, `LotArea`, `GrLivArea`, `TotalBsmtSF`, and `OverallQual` between `train_df` and `test_df` (such as identical builder-model townhomes).
2. **Adversarial Validation ROC-AUC**: Training a 5-fold `HistGradientBoostingClassifier` to distinguish `train_df` (`0`) from `test_df` (`1`) yields **`0.4911`**—right at the `0.50` random-guessing baseline, confirming no feature split bias.
3. **Two-Sample Kolmogorov–Smirnov (KS) Tests**: Comparing `train_df` and `test_df` across the six primary continuous features shows no statistically significant covariate shift (all $p \ge 0.53$):

| Feature | KS Statistic | $p$-value | Interpretation |
| :--- | :---: | :---: | :--- |
| `GrLivArea` | `0.0302` | `0.7712` | Balanced across Train & Holdout |
| `TotalBsmtSF` | `0.0246` | `0.9318` | Balanced across Train & Holdout |
| `1stFlrSF` | `0.0299` | `0.7826` | Balanced across Train & Holdout |
| `GarageArea` | `0.0254` | `0.9137` | Balanced across Train & Holdout |
| `LotArea` | `0.0321` | `0.7022` | Balanced across Train & Holdout |
| `YearBuilt` | `0.0368` | `0.5343` | Balanced across Train & Holdout |

### Split Distribution Visualizations

`src/visualization.py` verifies target and feature parity visually across `Train (80%)` and `Holdout Test (20%)`:

![Stratified Split Target Check](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/01_target_distribution.png)

Because the training set (`2,343` homes) is four times larger than the holdout test set (`587` homes), `plot_target_distribution()` normalizes both curves to the same area so their shapes can be compared directly. The two curves sit almost directly on top of each other, confirming that the stratified 80/20 split gave both sets the same mix of budget, mid-range, and luxury prices.

![Feature Distributions Across Splits](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/02_feature_distributions.png)

`plot_feature_distributions()` chooses a chart type suited to each variable type:

- **Continuous density curves**: Each numeric panel (`GrLivArea`, `TotalBsmtSF`, `1stFlrSF`, `GarageArea`, `LotArea`, `YearBuilt`) displays per-feature KDE overlays across Train and Holdout Test.
- **Discrete ordinal proportions**: `OverallQual` and `OverallCond` use grouped relative-proportion bars rather than smoothed KDE curves that invent fractional quality ratings.
- **Normalized neighborhood shares**: `Neighborhood` compares relative split proportions across the top 12 neighborhoods rather than raw counts, keeping comparisons clear despite the 4:1 split ratio (`2,343` vs. `587` rows).

---

## 3. Domain Feature Engineering & Fold-Isolated Preprocessing

Building reliable preprocessing for Ames Housing requires handling four nuances carefully: neighborhood-dependent `LotFrontage` imputation without cross-fold leakage, consistent categorical encoding across train/validation/test splits, preserving missing `GarageYrBlt` without distorting empty garages to year `0`, and tailoring feature representations separately for regularized linear models versus gradient-boosted trees.

`src/preprocessing.py` encapsulates every deterministic and stateful step inside custom `scikit-learn` transformers (`BaseEstimator`, `TransformerMixin`) and `Pipeline` objects. When cross-validation runs, every imputer, skew threshold, scaler, and encoder learns its parameters **strictly from each training fold** and applies `.transform()` cleanly to validation and test splits.

### Domain Feature Engineering (`AmesFeatureEngineer`)

`AmesFeatureEngineer` runs row-wise domain transformations without computing dataset-level statistics, expanding the **79** raw predictors into **94 engineered features (`+15` new)** and shifting the feature composition from `(36 numeric, 43 categorical)` to **`(70 numeric, 24 nominal categorical)`**:

1. **Nominal Recasting**: Converts integer-coded `MSSubClass` (`20–190`) to string so linear models one-hot encode dwelling styles rather than treating arbitrary class IDs as numeric magnitudes.
2. **Pre-Imputation Absence Flags (`6` indicators)**: Captures `HasGarage`, `HasBsmt`, `HasPool`, `HasFireplace`, `Has2ndFlr`, and `HasPorch` as explicit binary indicators before missing-value fills erase structural absences.
3. **Structural Missing Fills**: Maps categorical absences (`NONE_FILL_COLS`, `15` columns such as `Alley`, `PoolQC`, `FireplaceQu`) to `"None"` and zero-fills structural area/bath counts (`ZERO_FILL_COLS`, `9` columns), intentionally **excluding `GarageYrBlt`** so homes without garages are never assigned year `0`.
4. **Ordinal Rank Encoding (`ORDINAL_MAPS`)**: Converts `20` ordered text scales (e.g., `ExterQual`, `KitchenQual`, `BsmtExposure`, `GarageFinish`, `Functional`) into monotonic numerical ranks (`0–5`, `0–6`, or `0–7`) so linear models can exploit quality ordering directly.
5. **Aggregate Size, Age & Interaction Features (`9` engineered features)**:

| Engineered Feature | Formula / Logic | Corr. with `log1p(SalePrice)` (`train_df`) | Modeling Rationale |
| :--- | :--- | :---: | :--- |
| `Qual_x_TotalSF` | `OverallQual * TotalSF` | **`+0.8400`** | Quality-weighted total property footprint; strongest linear predictor |
| `Qual_x_GrLivArea` | `OverallQual * GrLivArea` | **`+0.8189`** | Captures multiplicative quality × above-grade living-area premium |
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` | **`+0.7873`** | Total enclosed footprint across basement and upper floors |
| `TotalBath` | `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath` | **`+0.6637`** | Effective whole-house bathroom capacity |
| `HouseAge` | `max(YrSold - YearBuilt, 0)` | **`-0.6203`** | Direct physical age at sale time |
| `GarageAge` | `max(YrSold - GarageYrBlt, 0)` if present, else `NaN` | **`-0.5876`** *(n=2,220)* | Garage depreciation while keeping missing garages as `NaN` |
| `YearsSinceRemod` | `max(YrSold - YearRemodAdd, 0)` | **`-0.5867`** | Recency of major structural updates |
| `TotalPorchSF` | Sum of `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `WoodDeckSF` | **`+0.3981`** | Condenses five sparse outdoor-space columns into one signal |
| `IsRemodeled` | `float(YearRemodAdd != YearBuilt)` | **`-0.0950`** | Distinguishes updated older homes from unrenovated builds |

Why do these nine engineered features help both regularized linear models and gradient-boosted trees?

- **Consolidating fragmented size and room counts (`TotalSF`, `TotalBath`, `TotalPorchSF`)**: Raw Ames columns split a home's livable footprint across basement, first floor, and second floor, and scatter bathrooms across four separate counts. Summing them boosts linear correlation substantially: **`TotalSF` (`+0.7873`)** outperforms `GrLivArea` (`+0.7070`), `TotalBsmtSF` (`+0.6192`), and `1stFlrSF` (`+0.6041`) individually, **`TotalBath` (`+0.6637`)** beats `FullBath` (`+0.5867`), and **`TotalPorchSF` (`+0.3981`)** aggregates five mostly-zero porch/deck columns into a denser signal.
- **Relative depreciation without the "brand-new garage" trap (`HouseAge`, `YearsSinceRemod`, `IsRemodeled`, `GarageAge`)**: Subtracting construction or remodel year from `YrSold` expresses age relative to transaction date rather than raw calendar year. Notice two subtleties: `IsRemodeled` has a slight negative standalone correlation (`-0.0950`) only because brand-new homes are rarely remodeled (`YearRemodAdd == YearBuilt`), yet conditionally it helps separate renovated older homes from unrenovated ones of the same `HouseAge`. Meanwhile, keeping `GarageAge` as `NaN` when `GarageYrBlt` is missing prevents a zero-fill from falsely signaling a brand-new 0-year-old garage (`HasGarage = 0` already handles absence). Each downstream pipeline handles that `NaN` in the way that suits its algorithm: the linear pipeline fills `NaN` with the training-fold median (~`28` years, centered to `0` by `StandardScaler`) while `HasGarage = 0` carries the no-garage price offset, whereas the tree pipeline passes `NaN` straight through so GBDT routes missing garages natively.
- **Giving linear models explicit interactions (`Qual_x_TotalSF`, `Qual_x_GrLivArea`)**: Decision trees naturally model interactions by splitting on `OverallQual` and then `TotalSF` down the same branch, whereas Ridge, Lasso, and Elastic Net are additive unless interactions are supplied explicitly. Adding `OverallQual * TotalSF` lets linear models capture that an extra square foot in an `OverallQual = 9` build commands a far higher price premium than in an `OverallQual = 4` build—making **`Qual_x_TotalSF` (`+0.8400`)** slightly stronger than even `OverallQual` (`+0.8303`) on `train_df`.

```python
# Create deterministic binary flags, structural fills, ordinal ranks, and domain interactions
# without learning dataset-level statistics, keeping CV folds strictly isolated.
class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        for col, flag in [
            ("GarageArea", "HasGarage"),
            ("TotalBsmtSF", "HasBsmt"),
            ("PoolArea", "HasPool"),
            ("Fireplaces", "HasFireplace"),
            ("2ndFlrSF", "Has2ndFlr"),
        ]:
            if col in df.columns:
                df[flag] = (df[col].fillna(0) > 0).astype(float)

        for col in NONE_FILL_COLS:
            if col in df.columns:
                df[col] = df[col].fillna("None").astype(str)
        for col in ZERO_FILL_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        for col, mapping in ORDINAL_MAPS.items():
            if col in df.columns:
                df[col] = df[col].astype(str).map(mapping).astype(float)

        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBath"] = (
            df["FullBath"].fillna(0.0) + 0.5 * df["HalfBath"].fillna(0.0)
            + df["BsmtFullBath"].fillna(0.0) + 0.5 * df["BsmtHalfBath"].fillna(0.0)
        )
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        df["YearsSinceRemod"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(float)
        df["GarageAge"] = np.where(
            df["GarageYrBlt"].notna(), np.maximum(df["YrSold"] - df["GarageYrBlt"], 0.0), np.nan
        )
        df["Qual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]
        df["Qual_x_TotalSF"] = df["OverallQual"] * df["TotalSF"]
        return df
```

### Fold-Fitted Stateful Transformers

Two custom transformers handle statistics that **must** be learned solely from training folds:

- **`NeighborhoodLotFrontageImputer`**: Learns per-`Neighborhood` medians and a global fallback median of `LotFrontage` inside `.fit()`, preventing validation or test medians from leaking across cross-validation folds.
- **`SkewLogTransformer(skew_threshold=0.75)`**: Scans numeric columns inside `.fit()` and flags non-negative, multi-valued columns (`nunique > 2`) with $|\text{skew}| > 0.75$. On `train_df` (`2,343` rows), it automatically selects **38** skewed numeric features (including `LotFrontage`, `LotArea`, `MasVnrArea`, and `BsmtFinSF1`) and applies `np.log1p` inside `.transform()`, leaving binary flags (`HasGarage`, `IsRemodeled`) untouched.

```python
# Learn per-Neighborhood LotFrontage medians and skewed-column indices strictly in fit().
class NeighborhoodLotFrontageImputer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y=None):
        self.global_median_ = float(X["LotFrontage"].median())
        self.neighborhood_medians_ = (
            X.groupby("Neighborhood", observed=True)["LotFrontage"].median().to_dict()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        mapped = df["Neighborhood"].map(self.neighborhood_medians_)
        df["LotFrontage"] = df["LotFrontage"].fillna(mapped).fillna(self.global_median_)
        return df


class SkewLogTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, skew_threshold: float = 0.75):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.skewed_indices_ = []
        for idx in range(arr.shape[1]):
            finite = arr[:, idx][np.isfinite(arr[:, idx])]
            if len(finite) >= 10 and np.unique(finite).size > 2 and np.min(finite) >= 0:
                if abs(float(skew(finite))) > self.skew_threshold:
                    self.skewed_indices_.append(idx)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        for idx in self.skewed_indices_:
            arr[:, idx] = np.log1p(np.maximum(arr[:, idx], 0.0))
        return arr
```

### Linear vs. Tree Preprocessing Pipelines

Because regularized linear models and gradient-boosted trees expect fundamentally different feature representations, `src/preprocessing.py` constructs two specialized pipelines on top of the same `94` engineered columns (`70` numeric + `24` nominal categorical):

| Pipeline Builder | Numeric Treatment (`70` cols) | Categorical Treatment (`24` cols) | Output Shape (`train_df`) |
| :--- | :--- | :--- | :---: |
| **`build_linear_preprocessor()`** *(Ridge, Lasso, Elastic Net)* | `SimpleImputer(strategy="median")` → `SkewLogTransformer(0.75)` → `StandardScaler()` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` (`196` dummy cols) | **`(2343, 266)`** |
| **`build_tree_preprocessor()`** *(GBDT)* | `"passthrough"` (preserves `NaN` in `GarageYrBlt` / `GarageAge` for native tree routing) | `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)` | **`(2343, 94)`** |

```python
# Construct tailored preprocessing pipelines for linear models (dense one-hot + scaled numerics)
# and gradient-boosted trees (passthrough NaNs + aligned ordinal codes).
def build_linear_preprocessor(X_sample: pd.DataFrame) -> Pipeline:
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
    col_tx = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])
    return Pipeline([
        ("engineer", AmesFeatureEngineer()),
        ("frontage", NeighborhoodLotFrontageImputer()),
        ("columns", col_tx),
    ])
```

### Engineering Lesson: Why `StandardScaler` Beat `RobustScaler` for Coordinate Descent

When prototyping the linear pipeline, we initially paired `SkewLogTransformer` with `RobustScaler` (which scales by the interquartile range, $Q_{75} - Q_{25}$). In Ames Housing, however, several sparse continuous features—such as `PoolArea` (`99.6%` zeros), `LowQualFinSF`, `3SsnPorch`, and `ScreenPorch`—have **$\text{IQR} = 0$**. Whenever `IQR == 0`, `RobustScaler` silently falls back to `scale = 1.0`, leaving `PoolArea` in raw square feet (`0–800`) alongside unit-scaled features and `[0, 1]` one-hot dummies.

That severe scale mismatch produced an ill-conditioned Gram matrix, causing `LassoCV` and `ElasticNetCV` coordinate descent to emit dozens of `ConvergenceWarning`s and take well over two minutes across folds. Switching to `StandardScaler` after `SkewLogTransformer` (and tuning the `alpha` floor to `1e-4` with `tol=1e-3`) gave every numeric column unit variance, eliminated every convergence warning, and cut full end-to-end runtime down to **40 seconds**.

---

## 4. Regularized Linear Models Deep Dive: Ridge, Lasso & Elastic Net

After feature engineering and one-hot encoding, our linear feature matrix reaches **`266` features** on `2,343` training homes. Fitting unregularized Ordinary Least Squares (OLS) here is risky for two reasons:

1. **Multicollinearity**: Strongly correlated continuous features (`GarageCars`–`GarageArea`, `TotalBsmtSF`–`1stFlrSF`, `TotalSF`–`GrLivArea`–`Qual_x_TotalSF`) cause unpenalized linear weights to swing wildly with opposite signs to offset one another.
2. **High-Cardinality Rare Dummies**: Out of `196` one-hot columns, several categories appear only a handful of times (such as rare roof materials, zoning classes, or miscellaneous features). Without regularization, OLS overfits those sparse columns and blows up predictions on unseen homes.

Regularized linear regression solves both problems by adding a penalty on coefficient magnitudes while fitting `log1p(SalePrice)`.

### Mathematical Intuition: Ridge vs. Lasso vs. Elastic Net

Let $y = \ln(1 + \text{SalePrice})$ and $X \in \mathbb{R}^{n \times 266}$ be the standardized training matrix. Each model balances prediction fit against a different coefficient penalty controlled by regularization strength $\alpha > 0$:

- **Ridge Regression ($L_2$ penalty)** shrinks all weights smoothly toward zero without eliminating any feature—sharing credit evenly across correlated predictors:

$$\min_{w, b} \; \|y - (Xw + b)\|_2^2 + \alpha \|w\|_2^2$$

- **Lasso Regression ($L_1$ penalty)** replaces squared weights with absolute values, creating corners in the constraint geometry that force redundant or weak coefficients to **exact zero** (embedded feature selection):

$$\min_{w, b} \; \frac{1}{2n}\|y - (Xw + b)\|_2^2 + \alpha \|w\|_1$$

- **Elastic Net ($L_1 + L_2$ penalty)** blends both penalties via mixing parameter $\rho = \text{l1\_ratio} \in (0, 1)$, retaining Lasso's sparsity while using $L_2$ shrinkage to keep correlated feature groups stable:

$$\min_{w, b} \; \frac{1}{2n}\|y - (Xw + b)\|_2^2 + \alpha \rho \|w\|_1 + \frac{\alpha (1 - \rho)}{2}\|w\|_2^2$$

*(Implementation detail: notice why Ridge's optimal $\alpha$ is orders of magnitude larger than Lasso's or Elastic Net's in scikit-learn—`Ridge` minimizes the **unnormalized** sum of squared errors $\|y - Xw\|_2^2$, whereas `Lasso` and `ElasticNet` divide the squared error by $2n$, scaling $\alpha$ down by roughly $2n \approx 4{,}686$.)*

### Cross-Validated Pipeline Implementation (`src/models.py`)

Rather than guessing penalty strengths manually, `make_model_pipelines()` bundles `build_linear_preprocessor(X_sample)` directly with scikit-learn's cross-validated selectors (`RidgeCV`, `LassoCV`, and `ElasticNetCV`) so hyperparameter selection runs strictly inside each training fold:

```python
# Build linear model pipelines pairing fold-isolated preprocessing with internal CV tuning
# over regularization strength (alpha) and Elastic Net L1/L2 mixing ratio (l1_ratio).
def make_model_pipelines(X_sample: pd.DataFrame, random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    ridge_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        ("reg", RidgeCV(alphas=np.logspace(-2, 4, 60), store_cv_results=True)),
    ])

    lasso_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        ("reg", LassoCV(
            alphas=np.logspace(-4.0, -0.5, 35),
            cv=5, max_iter=30000, tol=1e-3, n_jobs=-1, random_state=random_state,
        )),
    ])

    elastic_pipe = Pipeline([
        ("prep", build_linear_preprocessor(X_sample)),
        ("reg", ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
            alphas=np.logspace(-4.0, -0.5, 30),
            cv=5, max_iter=30000, tol=1e-3, n_jobs=-1, random_state=random_state,
        )),
    ])
    return {"Ridge": ridge_pipe, "Lasso": lasso_pipe, "ElasticNet": elastic_pipe}
```

### Observed Tuning, Sparsity & Accuracy Comparison

Evaluating all three linear pipelines under identical 5-fold cross-validation (`train_df`, `2,343` homes) and on the untouched 20% holdout set (`test_df`, `587` homes) yields remarkably tight accuracy—while revealing stark differences in **model sparsity**:

| Model | Selected $\alpha$ | `l1_ratio` | Active Features | Sparsity (%) | 5-Fold OOF RMSLE (Std) | Holdout Test RMSLE | Holdout $R^2$ ($\log$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge ($L_2$)** | `22.6951` | `0.0` | `266 / 266` | `0.00%` | `0.121109` (`0.012868`) | **`0.127780`** | **`0.905241`** |
| **Lasso ($L_1$)** | `0.000258` | `1.0` | `132 / 266` | `50.38%` | **`0.120553`** (`0.013054`) | `0.127925` | `0.905026` |
| **Elastic Net ($L_1 + L_2$)** | `0.000304` | `0.9` | `129 / 266` | **`51.50%`** | `0.120598` (`0.012964`) | `0.127801` | `0.905211` |

Two practical takeaways stand out immediately:

1. **Half the features are redundant**: Both **Lasso** (`132 / 266`) and **Elastic Net** (`129 / 266`, selecting `l1_ratio = 0.9`) prune more than **50%** of the encoded feature space to exact zero while actually improving 5-fold OOF RMSLE over Ridge (`0.120553` and `0.120598` vs. `0.121109`).
2. **Nearly identical generalization with distinct inductive bias**: On the holdout test set, all three sit within `0.00015` RMSLE (`0.127780–0.127925`, explaining `~90.5%` of log-price variance), yet Ridge spreads weight across all `266` columns while Elastic Net concentrates signal in `129` predictors.

### Regularization Paths, Sparsity & Top Coefficients

`_extract_regularization_diagnostics()` pulls the exact CV loss curves (`cv_results_` for Ridge, `mse_path_` for Lasso and Elastic Net), non-zero counts, and fitted weights from `full_models`:

![Regularization Analysis: Alpha Paths, Sparsity and Top Coefficients](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/04_regularization_analysis.png)

- **Left (Regularization Path)**: Every model traces a bias–variance curve across $\log_{10}(\alpha)$, with three important details visible right away:
  1. **Why Ridge sits far to the right and diverges from Lasso & Elastic Net**: Two effects combine here—one from `scikit-learn`'s objective scaling and one from $L_1$ vs. $L_2$ geometry. First, `Ridge` minimizes the *unnormalized* sum of squared errors ($\|y - Xw\|_2^2 + \alpha\|w\|_2^2$), whereas `Lasso` and `ElasticNet` divide the squared error by $2n$. With $n = 2{,}343$, $2n = 4{,}686 \approx 10^{3.67}$, which shifts Ridge's effective $\alpha$ scale roughly **`+3.7` $\log_{10}$ units** to the right. Second, at $\log_{10}(\alpha) = -0.5$ ($\alpha \approx 0.32$), $L_1$ penalties force almost every feature coefficient to **exact zero**, collapsing Lasso and Elastic Net toward a constant mean prediction (pushing CV RMSLE up to `0.34–0.37`). By contrast, $L_2$ shrinks weights asymptotically without zeroing them out, so Ridge stays nearly flat around `0.12` across four orders of magnitude before slowly underfitting around $\alpha \in [10^3, 10^4]$.
  2. **Why Lasso and Elastic Net nearly overlap**: Internal CV selected **`l1_ratio = 0.9`** for Elastic Net (`90%` $L_1$ + `10%` $L_2$), so its curve tracks pure Lasso (`l1_ratio = 1.0`) closely, rising just slightly less steeply at $\log_{10}(\alpha) = -0.5$ (`~0.345` vs. `~0.370`) thanks to its 10% $L_2$ term.
  3. **Why Lasso & Elastic Net start at `-4` while Ridge starts at `-2`**: Each model's grid in `make_model_pipelines()` is centered on its own effective regularization regime—`np.logspace(-4.0, -0.5, ...)` (`10^-4` to `10^-0.5`) for Lasso/Elastic Net (whose optima sit around $\log_{10}(\alpha) \approx -3.5$), versus `np.logspace(-2, 4, 60)` (`10^-2` to `10^4`) for Ridge (whose optimum sits at $\log_{10}(22.70) \approx +1.36$). Extending Ridge down to `10^-4` would simply trace unpenalized OLS, while extending Lasso up to `10^4` would only plot a flat all-zero constant model.
- **Middle (Sparsity at $\alpha^*$)**: Evaluated right at each model's dashed optimal $\alpha^*$ line on the left (`+1.36` for Ridge, `-3.59` for Lasso, and `-3.52` for Elastic Net), these counts show the geometric consequence of the left panel: Ridge's smooth $L_2$ shrinkage keeps all `266` features active (`0%` sparsity, mirroring its flat blue path), whereas Lasso and Elastic Net (`l1_ratio = 0.9`, matching their nearly identical paths on the left) prune virtually the same half of the feature space (`132` and `129` active features) right *before* the steep underfitting cliff past $\log_{10}(\alpha) > -2$.
- **Right (Top 15 Elastic Net Coefficients at $\alpha^*$)**: These 15 bars represent the strongest surviving weights among the **`129` non-zero features** retained at Elastic Net's $\alpha^* = 0.000304$ sweet spot on the left curve. At that penalty, $L_1$ strips out `137` redundant dummies while preserving core housing drivers (`GrLivArea`, `TotalSF`, `OverallQual`, premium neighborhoods) and anomaly indicators (`RoofMatl_ClyTile`, `MiscFeature_Elev`); pushing $\alpha$ further right along the left curve begins zeroing out these genuine signals, triggering the sharp RMSLE spike. Because the target is `log1p(SalePrice)`, each coefficient $\beta_j$ translates cleanly to an approximate percentage price effect via $\exp(\beta_j) - 1$:

| Feature | Elastic Net Weight ($\beta$) | Approx. Price Impact ($\exp(\beta) - 1$) | Interpretation |
| :--- | :---: | :---: | :--- |
| `RoofMatl_ClyTile` | `-0.7874` | `-54.5%` | Rare roof-material outlier flag (clay tile, linked to extreme anomaly sales) |
| `MiscFeature_Elev` | `-0.5891` | `-44.5%` | Rare elevator feature indicator capturing atypical property records |
| `Neighborhood_GrnHill` | `+0.1093` | `+11.6%` | Premium Green Hills neighborhood location uplift |
| `SaleCondition_Abnorml` | `-0.1052` | `-10.0%` | Discount associated with abnormal/foreclosure/short sales |
| `MSZoning_A (agr)` | `-0.1050` | `-10.0%` | Agricultural zoning discount relative to standard residential |
| `GrLivArea` | `+0.0939` | `+9.8%` per $+1\sigma$ | Largest continuous living-area effect (after `log1p` + standardization) |
| `Exterior1st_BrkFace` | `+0.0748` | `+7.8%` | Brick-face exterior premium |
| `Neighborhood_NridgHt` | `+0.0742` | `+7.7%` | Northridge Heights neighborhood premium |
| `Neighborhood_StoneBr` | `+0.0721` | `+7.5%` | Stone Brook neighborhood premium |
| `TotalSF` | `+0.0709` | `+7.3%` per $+1\sigma$ | Total basement + above-grade square footage |
| `OverallQual` | `+0.0697` | `+7.2%` per $+1\sigma$ | Core construction quality rating |

*(Notice the scale difference when reading coefficients: binary one-hot dummies show the shift when that category equals `1`—and rare categories like `RoofMatl_ClyTile` can absorb extreme individual sales—whereas standardized numeric features like `GrLivArea`, `TotalSF`, and `OverallQual` represent the price change per **+1 standard deviation** increase across the market.)*

---

## 5. Benchmarking Against GBDT & Nested Ensembling

Regularized linear models establish a strong, interpretable baseline around `0.1206` OOF RMSLE, yet real-estate pricing also contains sharp non-linear interactions—such as diminishing returns on square footage inside older neighborhoods, or sudden thresholds when homes lack central air, basements, or garages. Gradient-boosted decision trees (**GBDT**) capture those non-linear splits automatically.

In this section, we evaluate a multi-seed GBDT model under the exact same 5-fold cross-validation protocol and combine it with Ridge, Lasso, and Elastic Net using nested out-of-fold ensembling.

### Multi-Seed Gradient Boosting (`MultiSeedGBDT`)

To keep tree predictions stable and reduce variance from random subsampling and split tie-breaking, `MultiSeedGBDT` averages predictions across three random seeds (`SEEDS = [42, 2024, 777]`). It automatically uses `LGBMRegressor` when `lightgbm` is installed, or `HistGradientBoostingRegressor` (with shallow `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=1.0`, and built-in early stopping) otherwise—paired directly with `build_tree_preprocessor()` so missing `GarageAge` / `GarageYrBlt` values stay intact for native tree routing:

```python
# Average multiple seeded GBDT models paired with ordinal tree preprocessing
# to stabilize predictions and preserve native NaN routing.
class MultiSeedGBDT(BaseEstimator, RegressorMixin):
    def _build_single(self, seed: int):
        if HAS_LIGHTGBM:
            from lightgbm import LGBMRegressor
            return LGBMRegressor(
                n_estimators=700, learning_rate=0.03, max_depth=4, num_leaves=15,
                min_child_samples=15, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
                random_state=seed, n_jobs=-1, verbosity=-1,
            )
        return HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.04, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
            random_state=seed,
        )
```

### Preventing Ensemble Overfitting with Nested Out-of-Fold Validation

A common pitfall when building ensembles is fitting blend weights or a stacking meta-learner on the full out-of-fold (OOF) prediction matrix and then reporting the training score on that same matrix—which subtly leaks validation targets into the ensemble weights.

`run_cv_benchmark()` avoids that pitfall using **nested out-of-fold evaluation** across the exact same 5-fold `KFold` splits:

1. **Constrained Simplex Blending (`WeightedBlend`)**: Uses **Sequential Least Squares Programming (`SLSQP`)** via `scipy.optimize.minimize(..., method="SLSQP")`, an iterative constrained optimizer that handles both non-negative box bounds ($0 \le w_m \le 1$) and the equality constraint ($\sum_m w_m = 1$) natively while minimizing log-space MSE. Inside each outer fold, weights are fitted strictly on the other 4 folds (`oof_matrix[tr_idx]`) and applied to `oof_matrix[va_idx]`.
2. **Ridge Stacking (`RidgeStack`)**: Fits a `RidgeCV` meta-learner (`alphas=np.logspace(-2, 3, 40)`) on `oof_matrix[tr_idx]` inside each outer fold, allowing an unconstrained linear combination plus intercept before predicting `oof_matrix[va_idx]`.

```python
# Fit ensemble blend weights and RidgeCV meta-learners inside each outer CV fold
# so reported ensemble OOF metrics remain strictly out-of-sample.
for tr_idx, va_idx in fold_splits:
    w_fold = _fit_blend_weights(oof_matrix[tr_idx], y_train_log[tr_idx])
    pred_blend_fold = oof_matrix[va_idx] @ w_fold
    oof_blend[va_idx] = pred_blend_fold

    stack_meta = RidgeCV(alphas=np.logspace(-2, 3, 40))
    stack_meta.fit(oof_matrix[tr_idx], y_train_log[tr_idx])
    oof_stack[va_idx] = stack_meta.predict(oof_matrix[va_idx])
```

Once nested OOF validation finishes, the global blend weights and global `RidgeStack` meta-learner are refit on the full OOF matrix (`2,343` rows) for inference on the untouched `587`-home holdout test set.

### Full 5-Fold CV & Holdout Benchmark Results

| Model | 5-Fold OOF RMSLE (Std) | Holdout Test RMSLE | Holdout RMSE (USD) | Holdout MAE (USD) | Holdout $R^2$ ($\log$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeightedBlend** *(SLSQP Simplex)* | **`0.114645`** (`0.012325`) | `0.121195` | \$25,679 | \$14,147 | `0.914757` |
| **RidgeStack** *(`RidgeCV` Meta)* | `0.115182` (`0.012305`) | **`0.121178`** | \$25,846 | **\$14,105** | **`0.914780`** |
| **GBDT** *(`HistGradientBoostingRegressor`)* | `0.117715` (`0.013114`) | `0.125054` | **\$25,334** | \$14,846 | `0.909242` |
| **Lasso** *($\alpha = 0.000258$)* | `0.120553` (`0.013054`) | `0.127925` | \$29,667 | \$15,157 | `0.905026` |
| **ElasticNet** *($\alpha = 0.000304, \rho = 0.9$)* | `0.120598` (`0.012964`) | `0.127801` | \$29,592 | \$15,176 | `0.905211` |
| **Ridge** *($\alpha = 22.6951$)* | `0.121109` (`0.012868`) | `0.127780` | \$29,778 | \$15,324 | `0.905241` |

![Model Benchmark: Ridge, Lasso, Elastic Net, GBDT & Ensembles](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/03_model_cv_comparison.png)

Three clear patterns emerge from the benchmark:

1. **Ensembling beats every individual model on both CV and Holdout**: `WeightedBlend` lowers 5-fold OOF RMSLE by **`0.0031`** relative to `GBDT` alone (`0.114645` vs. `0.117715`) and by **`~0.0060`** relative to the individual linear models (`0.120553–0.121109`). On the untouched 587-home holdout set, both ensembles improve RMSLE by nearly **`0.0039`** over `GBDT` (`0.1212` vs. `0.1251`) and drop MAE from \$14,846–\$15,324 down to ~\$14,105–\$14,147.
2. **Simplex constraints protect out-of-sample generalization**: `WeightedBlend` edges out `RidgeStack` on nested OOF RMSLE (`0.114645` vs. `0.115182`) because non-negative weights summing to `1.0` prevent the meta-learner from fitting a negative intercept (`-0.0676` in `RidgeStack`, $\alpha = 2.0309$) or extrapolating beyond base-model predictions, while both ensembles perform virtually identically on the holdout set (`0.121195` vs. `0.121178`).
3. **Why GBDT wins on dollar RMSE despite higher RMSLE**: `GBDT` posts the lowest single-model dollar RMSE (\$25,334 vs. \$25,679 for `WeightedBlend`) because linear models can overshoot slightly in dollar terms when `expm1` exponentiates high-end predictions (`Qual_x_TotalSF` / large `GrLivArea`), whereas tree leaf values stay bounded—yet on the primary log-scale **RMSLE** and **MAE**, blending linear extrapolation with tree splits wins decisively.

### Why the Ensemble Works: Error Diversity & Optimal Weights

To verify *why* combining linear models and trees helps, we inspect the correlation of out-of-fold residuals ($y_{\log} - \hat{y}_{\log}$) across the four base learners alongside the global SLSQP blend weights:

![Ensemble Error Diversity and Optimal Simplex Blend Weights](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/03b_ensemble_diversity_and_weights.png)

- **High correlation within linear models (`0.988–1.000`)**: `Ridge`, `Lasso`, and `ElasticNet` share almost identical residual patterns (`0.9876` between Ridge and Lasso; `0.9996` between Lasso and Elastic Net), because all three live in the same additive log-linear hypothesis space.
- **Substantial diversity between linear models and GBDT (`0.822–0.827`)**: Residual correlations between `GBDT` and the linear models drop to `0.8225` (Ridge), `0.8266` (Elastic Net), and `0.8268` (Lasso). When one model family misprices an unusual property, the other family's errors do not move in lockstep—creating genuine variance reduction when averaged.
- **Balanced 43.4% Linear / 56.6% Tree Split**: Because Ridge, Lasso, and Elastic Net have correlated residuals, SLSQP splits the linear share evenly across them (`14.4%` Ridge, `14.6%` Lasso, `14.4%` Elastic Net = **`43.4%` total**) and pairs it with **`56.6%` GBDT** (closely echoed by `RidgeStack`'s `0.1685 / 0.1663 / 0.1609 / 0.5099` meta-weights).

---

## 6. Holdout Residual Diagnostics & Outlier Sensitivity Analysis

Aggregate metrics like `0.1212` RMSLE tell us how accurate our winning `WeightedBlend` is on average, but they hide *where* errors concentrate: whether the model is biased toward cheap or expensive homes, whether variance grows with property size, and how much extreme sales drive tail error.

`src/diagnostics.py` runs three post-hoc checks strictly on the untouched **`587`-home holdout set (`test_df`)**.

### Residual Diagnostics (`WeightedBlend` on `587` Holdout Homes)

Evaluating log residuals $e_i = \ln(1 + y_i) - \ln(1 + \hat{y}_i)$ across all `587` holdout properties confirms clean calibration across the bulk of the housing market:

| Diagnostic Metric | Observed Value | Interpretation |
| :--- | :---: | :--- |
| **Holdout RMSLE / $R^2$ ($\log$)** | `0.121195` / `0.914757` | Explains `91.5%` of holdout log-price variance |
| **Mean Log Residual** | `+0.0020` | Near-zero global bias (underpredicts by only ~`0.2%` on average) |
| **Std of Log Residuals** | `0.1212` | Tight dispersion across `587` unseen homes |
| **Pearson $r$ vs. Fitted Values** | `0.0579` ($p = 0.1613$) | No statistically significant heteroscedasticity across price predictions |
| **Pearson $r$ vs. `GrLivArea`** | `-0.0684` ($p = 0.0979$) | No systematic linear drift left along living area |
| **Shapiro–Wilk Normality Test** | `0.8261` ($p = 9.71 \times 10^{-25}$) | Non-normal heavy tails driven by a handful of extreme sale-condition anomalies |

![Holdout Residual Diagnostics](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/05_holdout_diagnostics.png)

- **Left (Predicted vs. Actual)**: Predictions hug the $y = x$ identity line tightly from `10.5` (~\$36k) to `13.3` (~\$597k), with one visible downward outlier at predicted `~13.0` vs. actual `~12.1`.
- **Middle & Right (Residuals vs. Fitted & `GrLivArea`)**: The cloud of residuals (`|resid| <= 0.30`) sits centered symmetrically around zero with flat spread—confirming why Pearson correlations against fitted prices ($p = 0.1613$) and `GrLivArea` ($p = 0.0979$) are insignificant. However, the red `X` points (`|resid| > 0.30`) explain the Shapiro–Wilk tail departure: most notably, the **1 untouched `Partial`-sale home above `4,000 sq ft`** (`GrLivArea = 4,676`, far right of Panel C) sits at `residual ≈ -0.89`, meaning the model priced its size/quality fairly around normal market value while the actual partial transaction closed far below it.

### Error Breakdown Across `SalePrice` Quartiles

Splitting the `587` holdout homes into four equal-count price quartiles reveals how error behaves differently on log vs. dollar scales:

| Price Tier (`SalePrice` Quartile) | Count | Price Range (USD) | Holdout RMSLE | Dollar RMSE | Dollar MAE | Median Abs. % Error (MdAPE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1: Budget** | `148` | \$35,000 – \$130,000 | `0.1460` | \$13,893 | \$8,993 | `5.97%` |
| **Q2: Mid-Low** | `146` | \$130,250 – \$160,000 | `0.1220` | \$21,870 | \$10,517 | **`4.21%`** |
| **Q3: Mid-High** | `146` | \$160,250 – \$213,133 | **`0.1042`** | \$25,964 | \$12,293 | `4.45%` |
| **Q4: Luxury** | `147` | \$213,750 – \$611,657 | `0.1077` | \$35,976 | \$24,783 | `6.57%` |

Three clear market patterns stand out:

1. **Middle-market precision (`Q2–Q3`)**: Typical suburban homes (\$130k–\$213k) achieve **`4.21%–4.45%` median error** (`0.1042–0.1220` RMSLE) because comparable sales are dense.
2. **Budget-tier percentage sensitivity (`Q1`)**: `Q1` posts the lowest dollar error (\$8,993 MAE) yet the highest log-scale RMSLE (`0.1460`), because even a \$10k swing on a \$50k distressed or abnormal sale translates into a `20%` log discrepancy.
3. **Luxury customization spread (`Q4`)**: `Q4` keeps strong log accuracy (`0.1077` RMSLE) while dollar MAE rises (\$24,783, `6.57%` MdAPE) due to bespoke finishes, thinner high-end comparables, and the single `4,676 sq ft` `Partial`-sale outlier inside `Q3/Q4`.

### Training-Only Outlier Sensitivity Experiment (`_run_outlier_sensitivity`)

Recall from Section 2 that `3` extreme `Partial`-sale properties (`GrLivArea > 4,000 sq ft`, sold for \$160k–\$185k) stand out sharply from the rest of the market. Under our 80/20 stratified split, **`2` of those anomalies landed in `train_df` and `1` landed in `test_df`**.

A common mistake in Kaggle tutorials is deleting those outliers from the **entire** dataset before splitting—which artificially improves validation/test scores simply by erasing hard test points. Instead, `_run_outlier_sensitivity()` tests outlier removal **honestly**: it drops the `2` outliers **strictly inside training folds** while leaving every validation fold and the `587`-home holdout set completely untouched:

```python
# Drop extreme Partial-sale outliers strictly inside training folds while keeping
# validation folds and the 587-row holdout test set untouched.
for tr_idx, va_idx in fold_splits:
    keep_tr = tr_idx[~outlier_mask[tr_idx]]
    X_tr, y_tr = X_train.iloc[keep_tr], y_train_log[keep_tr]
    X_va = X_train.iloc[va_idx]
    for m in model_names:
        pipe = clone(base_templates[m])
        pipe.fit(X_tr, y_tr)
        oof_clean[m][va_idx] = pipe.predict(X_va)
```

| Model | OOF RMSLE (All Train) | OOF RMSLE (Excl. 2 Train Outliers) | Holdout RMSLE (All Train) | Holdout RMSLE (Excl. 2 Train Outliers) | Holdout $\Delta$ RMSLE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge** | `0.121109` | `0.122797` | `0.127780` | `0.129078` | **`+0.001298`** |
| **Lasso** | `0.120553` | `0.123775` | `0.127925` | `0.129415` | `+0.001490` |
| **ElasticNet** | `0.120598` | `0.123572` | `0.127801` | `0.129464` | `+0.001664` |
| **GBDT** | `0.117715` | `0.119827` | `0.125054` | `0.129485` | `+0.004432` |
| **WeightedBlend** | **`0.114645`** | **`0.117767`** | **`0.121195`** | **`0.125162`** | `+0.003968` |

![Price-Tier Error Breakdown and Outlier Sensitivity](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing/main/figures/06_tier_and_outlier_sensitivity.png)

This controlled experiment yields two counter-intuitive—and deeply practical—insights:

1. **Removing training outliers can *hurt* honest test performance**: When `2` extreme `Partial`-sale examples are stripped from training, every model's error rises on both CV (`+0.0017` to `+0.0032`) and the untouched holdout (`+0.0013` to `+0.0044`). Without seeing any large `Partial` sales during training, the models have no mechanism to temper their predictions on the `1` held-out `Partial` anomaly.
2. **Regularized linear models degrade 3× less than GBDT**: Removing those `2` rows hurts `GBDT` by **`+0.0044`** on holdout (`0.1251 → 0.1295`), whereas `Ridge` shifts by only **`+0.0013`** (`0.1278 → 0.1291`). Because $L_2$/$L_1$ shrinkage constrains global slopes across all `2,341` remaining homes, regularized linear regression is markedly more resilient when rare extreme regimes are absent from training.

---

## 7. Prediction Verification, Limitations & Next Steps

Before saving model predictions to disk, a production-ready pipeline should verify that inverted predictions pass basic physical and structural sanity checks—catching silent bugs like negative prices, `NaN`/`inf` explosions from extreme `expm1` values, or row misalignments before downstream reporting.

### Automated Prediction Verification (`validate_and_save_predictions`)

At the end of `main.py`, `validate_and_save_predictions()` inverts the log-scale ensemble predictions back into USD via `np.expm1`, enforces assertions on length, finiteness, and positivity, exports `outputs/holdout_predictions.csv`, and logs quantile alignment across all `587` holdout properties:

```python
# Invert log1p ensemble predictions back to USD, enforce length/finite/positivity
# sanity assertions, and compare actual vs. predicted quantiles before saving.
def validate_and_save_predictions(
    test_df: pd.DataFrame,
    pred_log: np.ndarray,
    output_path: Path,
) -> Dict[str, Any]:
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
```

Comparing the empirical quantiles of actual vs. `WeightedBlend`-predicted holdout prices shows tight market calibration across the full price spectrum:

| Percentile | Actual Holdout `SalePrice` | Predicted `SalePrice` (`WeightedBlend`) | Difference |
| :---: | :---: | :---: | :---: |
| **5th** | \$87,375 | \$90,978 | +\$3,603 (+4.1%) |
| **25th** | \$130,000 | \$128,250 | -\$1,750 (-1.3%) |
| **50th (Median)** | \$160,000 | \$159,308 | -\$692 (-0.4%) |
| **75th** | \$213,442 | \$214,083 | +\$641 (+0.3%) |
| **95th** | \$348,240 | \$326,897 | -\$21,343 (-6.1%) |

Across the interquartile bulk (`25th–75th` percentiles), predicted quantiles track actual prices within `~0.3%–1.3%`, with mild conservatism at the 95th percentile (\$326.9k vs. \$348.2k) where high-end sales thin out.

### Reproducing the Full Pipeline

All code, notebooks, figures, and summary outputs are available in the companion GitHub repository ([`Minhhoang2606/ridge-lasso-elasticnet-ames-housing`](https://github.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing)). You can regenerate all `10` figures in `figures/`, `outputs/holdout_predictions.csv`, and `outputs/experiment_summary.json` from the command line or execute the notebook directly:

```bash
# Run the modular pipeline script end-to-end
python main.py

# Or execute the interactive walkthrough notebook in place
jupyter nbconvert --to notebook --execute --inplace ames_regularized_regression.ipynb
```

### Honest Limitations

1. **Single-backend GBDT by default**: Locally, `MultiSeedGBDT` defaults to `HistGradientBoostingRegressor` unless `lightgbm` is installed. Adding `LightGBM`, `XGBoost`, or `CatBoost` alongside regularized linear models could push accuracy slightly further via tree-architecture diversity.
2. **Tail sensitivity to abnormal `Partial` sales**: As seen in Section 6, the `1` held-out `4,676 sq ft` `Partial`-sale anomaly (`residual ≈ -0.89`) accounts for a disproportionate share of squared log error in the upper tail. Standard features alone cannot distinguish whether a huge new home will sell at full luxury value or at a steep partial-completion discount.
3. **Log-space optimization vs. dollar-scale RMSE**: Training on `log1p(SalePrice)` is exact for **RMSLE**, but inverting via `np.expm1` alone carries a small downward Jensen's-inequality bias when evaluated on raw dollar RMSE. Workflows optimizing dollar RMSE directly should apply Duan's smearing factor ($\frac{1}{n}\sum_i \exp(\hat{e}_i)$) learned on training OOF residuals.

### Next Steps & Key Takeaways

Future extensions worth exploring on top of this foundation include:

- Installing `lightgbm` and `optuna` to tune `LGBMRegressor` hyperparameters inside the same `MultiSeedGBDT` interface, and testing `XGBoost` / `CatBoost` as additional ensemble members.
- Engineering explicit sale-condition interactions (such as `SaleCondition_Partial * GrLivArea`) or fitting quantile-loss GBDTs to generate prediction intervals around atypical transactions.
- Evaluating fold-isolated regularized target encoding for `Neighborhood` and `MSSubClass` as a compact complement to 196-column one-hot encoding.

**Three core takeaways from this project:**

- **Fold-isolated preprocessing and proper scaling are non-negotiable**: Putting every imputer, skew transform, `StandardScaler`, and encoder inside `scikit-learn` `Pipeline`s prevents cross-fold leakage and resolves coordinate-descent convergence issues on sparse Ames features.
- **Regularized linear models offer both sparsity and structural diversity**: **Lasso** (`132/266` features) and **Elastic Net** (`129/266` features) match or edge out **Ridge** (`266/266`) while pruning half the feature space—and pairing them (`43.4%` weight) with **GBDT** (`56.6%` weight) lowers 5-fold OOF RMSLE from `0.1177` to **`0.1146`** (`0.1212` on untouched holdout).
- **Honest diagnostics beat cosmetic cleaning**: Evaluating errors across price quartiles and testing outlier removal *strictly inside training folds* reveals how rare anomalies actually affect unseen predictions and highlights the superior stability of $L_2$/$L_1$ shrinkage.

---

### Source Code & Data

- **Source Code (GitHub):** [Minhhoang2606/ridge-lasso-elasticnet-ames-housing](https://github.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing)
- **Dataset (Kaggle — Dean De Cock's Ames Housing Dataset):** [shashanknecrothapa/ames-housing-dataset](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset)
