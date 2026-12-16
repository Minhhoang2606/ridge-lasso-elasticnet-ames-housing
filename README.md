# Ridge, Lasso & Elastic Net Regression on Ames Housing

An end-to-end, reproducible tabular regression project on the **Ames Housing Dataset** (`data/Ames_Housing_Data.csv`, `2,930` residential sales, `79` predictors), comparing **Ridge ($L_2$)**, **Lasso ($L_1$)**, **Elastic Net ($L_1 + L_2$)**, and **Multi-Seed GBDT** (`HistGradientBoostingRegressor` / `LGBMRegressor`) with nested out-of-fold ensembling and holdout residual/outlier diagnostics.

---

## Project Structure

```text
.
├── data/
│   └── Ames_Housing_Data.csv            # Ames Housing Dataset (2,930 rows, 81 cols)
├── figures/                             # 10 auto-generated EDA, benchmark & diagnostic PNGs
├── outputs/
│   ├── holdout_predictions.csv          # Validated predictions on 587 untouched holdout homes
│   └── experiment_summary.json          # Full audit, CV, regularization & diagnostic metrics
├── src/
│   ├── config.py                        # Paths, seeds, ordinal mappings, feature metadata
│   ├── data_loader.py                   # Schema normalization, stratified 80/20 split & audit
│   ├── preprocessing.py                 # Fold-isolated feature engineering & transformers
│   ├── models.py                        # RidgeCV, LassoCV, ElasticNetCV, MultiSeedGBDT & ensembles
│   ├── diagnostics.py                   # Residual stats, quartile breakdown & outlier sensitivity
│   └── visualization.py                 # All 10 publication-quality figures
├── ames_regularized_regression.ipynb    # Executed walkthrough notebook with inline plots
├── main.py                              # Single-command pipeline entrypoint
├── requirements.txt
└── tests/
    └── test_pipeline.py                 # Unit tests for schema & fold-isolated transformers
```

---

## Verified Benchmark & Diagnostic Results

### Split Balance Audit (`2,343` Train / `587` Untouched Holdout Test)
- **Exact duplicate feature rows in full dataset**: `2` | **Train/Test structural signature matches**: `12`
- **5-Fold Adversarial Validation ROC-AUC** (`Train` vs. `Holdout Test`): **`0.4911`** (balanced feature distribution)
- **Two-Sample KS Tests** (`GrLivArea`, `TotalBsmtSF`, `1stFlrSF`, `GarageArea`, `LotArea`, `YearBuilt`): all $p \ge 0.53$

### 5-Fold Cross-Validation & Holdout Benchmark (`log1p(SalePrice)`)
| Model | OOF RMSLE | Fold Std | Holdout Test RMSLE | Holdout RMSE (\$) | Holdout MAE (\$) | Holdout $R^2$ ($\log$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WeightedBlend** (`0.144*Ridge + 0.146*Lasso + 0.144*ElasticNet + 0.566*GBDT`) | **0.114645** | 0.012325 | 0.121195 | \$25,679 | \$14,147 | 0.914757 |
| **RidgeStack** | 0.115182 | 0.012305 | **0.121178** | \$25,846 | **\$14,105** | **0.914780** |
| **GBDT** (`HistGradientBoostingRegressor`, 3 seeds) | 0.117715 | 0.013114 | 0.125054 | **\$25,334** | \$14,846 | 0.909242 |
| **Lasso** ($\alpha = 0.000258$) | 0.120553 | 0.013054 | 0.127925 | \$29,667 | \$15,157 | 0.905026 |
| **ElasticNet** ($\alpha = 0.000304$, $\text{l1\_ratio} = 0.9$) | 0.120598 | 0.012964 | 0.127801 | \$29,592 | \$15,176 | 0.905211 |
| **Ridge** ($\alpha = 22.6951$) | 0.121109 | 0.012868 | 0.127780 | \$29,778 | \$15,324 | 0.905241 |

### Regularization & Feature Sparsity
- **Ridge**: `266 / 266` active features (`0.00%` sparsity)
- **Lasso**: `132 / 266` active features (`50.38%` sparsity)
- **ElasticNet**: `129 / 266` active features (`51.50%` sparsity)

### Holdout Diagnostics (`WeightedBlend` on `587` Holdout Homes)
- **Residuals**: mean `+0.0020`, std `0.1212`; no significant correlation with fitted values ($r = 0.0579, p = 0.1613$) or `GrLivArea` ($r = -0.0684, p = 0.0979$).
- **Price-Tier Breakdown (`SalePrice` quartiles)**:
  - `Q1: Budget` (`$35k–$130k`, `n=148`): RMSLE `0.1460`, MdAPE `5.97%`
  - `Q2: Mid-Low` (`$130.25k–$160k`, `n=146`): RMSLE `0.1220`, MdAPE `4.21%`
  - `Q3: Mid-High` (`$160.25k–$213.1k`, `n=146`): RMSLE `0.1042`, MdAPE `4.45%`
  - `Q4: Luxury` (`$213.75k–$611.7k`, `n=147`): RMSLE `0.1077`, MdAPE `6.57%`
- **Training-Only Outlier Sensitivity** (`2` `Partial`-sale `GrLivArea > 4,000` homes excluded from training folds only; `1` remains in untouched holdout): excluding them worsens holdout RMSLE slightly across all models (`+0.0013` for `Ridge` vs. `+0.0044` for `GBDT`), illustrating linear shrinkage stability.

---

## Quickstart

Install dependencies, run unit tests, and execute the full pipeline:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
```

Or execute the notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace ames_regularized_regression.ipynb
```
