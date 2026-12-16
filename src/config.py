"""
Central configuration, paths, constants, and feature metadata for the Ames Housing pipeline.

Defines project filesystem locations, random seeds, cross-validation settings,
optional GBDT backend detection, and domain-specific column mappings.
"""

import importlib.util
from pathlib import Path

# Project directory structure anchored relative to this file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def to_project_relative(path: Path) -> str:
    """Convert paths inside PROJECT_ROOT to portable POSIX relative paths for exported outputs."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)

# Modeling and cross-validation configuration
TARGET = "SalePrice"
RANDOM_STATE = 42
N_SPLITS = 5
SEEDS = [42, 2024, 777]

# Optional GBDT backend detection (falls back to HistGradientBoostingRegressor when absent)
HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None

# Categorical columns where NaN encodes structural absence ("None") rather than missing data
NONE_FILL_COLS = [
    "Alley",
    "MasVnrType",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
]

# Numerical columns where NaN indicates absence (0.0); excludes GarageYrBlt to avoid year-0 distortion
ZERO_FILL_COLS = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
]

# Ordered quality and condition scales converted to numeric ranks
_QUAL_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
_FIN_TYPE_MAP = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}

ORDINAL_MAPS = {
    "ExterQual": _QUAL_MAP,
    "ExterCond": _QUAL_MAP,
    "BsmtQual": _QUAL_MAP,
    "BsmtCond": _QUAL_MAP,
    "HeatingQC": _QUAL_MAP,
    "KitchenQual": _QUAL_MAP,
    "FireplaceQu": _QUAL_MAP,
    "GarageQual": _QUAL_MAP,
    "GarageCond": _QUAL_MAP,
    "PoolQC": _QUAL_MAP,
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": _FIN_TYPE_MAP,
    "BsmtFinType2": _FIN_TYPE_MAP,
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "Utilities": {"ELO": 0, "NoSeWa": 1, "NoSewr": 2, "AllPub": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "CentralAir": {"N": 0, "Y": 1},
}

# Feature subsets used for exploratory visualization and split shift diagnostics
IMPORTANT_NUMERIC_FEATURES = [
    "GrLivArea",
    "TotalBsmtSF",
    "1stFlrSF",
    "GarageArea",
    "LotArea",
    "YearBuilt",
]
IMPORTANT_ORDINAL_FEATURES = ["OverallQual", "OverallCond"]
