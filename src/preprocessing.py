"""
Domain-Aware Preprocessing & Dimensionality Reduction Pipeline for Ames Housing.

Implements the 6-group missing-value imputation strategy, One-Hot Encoding
(1,460 x 281), Z-score standardization across the 34 numerical features,
PCA / TruncatedSVD dimensionality reduction, and 4-tier price discretization.

Authors (VNU University of Science — VNU-HUS):
- Tran Quang Vu
- Nguyen Hai Loc
- Tran Manh Toan
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


# Group 1: Structural absence categorical features -> fill with 'None'
COLS_STRUCTURAL_NONE = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]

# Group 2: Structural absence numerical features -> fill with 0
COLS_STRUCTURAL_ZERO = [
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "MasVnrArea",
]

# Group 4: Low-missingness categorical features -> fill with mode
COLS_MODE = [
    "MSZoning",
    "Electrical",
    "KitchenQual",
    "Exterior1st",
    "Exterior2nd",
    "SaleType",
]

# Nominal integer-coded features treated as categoricals (yielding 34 numeric + 281 total features)
NOMINAL_INT_COLS = ["MSSubClass", "MoSold"]

# Balanced 4-tier SalePrice thresholds (USD)
PRICE_THRESHOLDS = (130_000, 163_500, 214_000)
PRICE_TIER_NAMES = {
    0: "Low (< $130k)",
    1: "Lower-Mid ($130k - $163.5k)",
    2: "Upper-Mid ($163.5k - $214k)",
    3: "High (>= $214k)",
}


def load_and_preprocess(csv_path: str = "data/train.csv") -> Tuple[pd.DataFrame, pd.Series, Dict[str, int]]:
    """
    Load the 1,460-record training set and execute the 6-group preprocessing pipeline.

    Returns
    -------
    X_processed : pd.DataFrame of shape (1460, 281)
        Clean, standardized, one-hot encoded feature matrix with zero missing values.
    y : pd.Series of shape (1460,)
        Continuous `SalePrice` target in USD.
    stats : Dict[str, int]
        Diagnostic counts (initial_missing, final_missing, n_numeric, n_encoded_features).
    """
    df = pd.read_csv(csv_path)
    y = df["SalePrice"].copy()
    X = df.drop(columns=["Id", "SalePrice"]).copy()

    initial_missing = int(X.isna().sum().sum())

    # Group 1: Structural 'None'
    for col in COLS_STRUCTURAL_NONE:
        if col in X.columns:
            X[col] = X[col].fillna("None")

    # Group 2: Structural 0
    for col in COLS_STRUCTURAL_ZERO:
        if col in X.columns:
            X[col] = X[col].fillna(0)

    # Group 3: Neighborhood-grouped median for LotFrontage
    if "LotFrontage" in X.columns and "Neighborhood" in X.columns:
        X["LotFrontage"] = X.groupby("Neighborhood")["LotFrontage"].transform(
            lambda s: s.fillna(s.median())
        )
        X["LotFrontage"] = X["LotFrontage"].fillna(X["LotFrontage"].median())

    # Group 4: Mode imputation
    for col in COLS_MODE:
        if col in X.columns and X[col].isna().any():
            X[col] = X[col].fillna(X[col].mode()[0])

    # Group 5: Functional -> 'Typ'
    if "Functional" in X.columns:
        X["Functional"] = X["Functional"].fillna("Typ")

    # Group 6: Drop severely imbalanced Utilities (1459 AllPub vs 1 NoSeWa)
    if "Utilities" in X.columns:
        X = X.drop(columns=["Utilities"])

    # Fallback safety for any remaining missing entries
    for col in X.columns:
        if X[col].isna().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0])

    # Cast nominal integer codes to categorical strings
    for col in NOMINAL_INT_COLS:
        if col in X.columns:
            X[col] = X[col].astype(str)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    final_missing = int(X.isna().sum().sum())

    # Z-score standardization on the 34 numerical features
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    # One-Hot Encoding with drop_first=True to mitigate dummy-variable multicollinearity
    X_processed = pd.get_dummies(X, drop_first=True, dtype=float)

    stats = {
        "n_samples": int(X_processed.shape[0]),
        "n_raw_features": int(df.shape[1] - 2),
        "initial_missing": initial_missing,
        "final_missing": final_missing,
        "n_numeric_scaled": len(numeric_cols),
        "n_encoded_features": int(X_processed.shape[1]),
    }
    return X_processed, y, stats


def apply_dimensionality_reduction(
    X_processed: pd.DataFrame,
    n_components: int = 50,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Project the 281-dimensional feature matrix via PCA and TruncatedSVD.
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_processed)

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_svd = svd.fit_transform(X_processed)

    return {
        "X_pca": X_pca,
        "X_svd": X_svd,
        "pca_model": pca,
        "svd_model": svd,
        "pca_variance_retained": float(np.sum(pca.explained_variance_ratio_)),
        "svd_variance_retained": float(np.sum(svd.explained_variance_ratio_)),
    }


def create_price_tiers(y: pd.Series) -> pd.Series:
    """
    Discretize continuous `SalePrice` into 4 balanced market tiers:
      - Class 0 (< $130,000)         : 365 homes
      - Class 1 ($130,000 - $163,499): 367 homes
      - Class 2 ($163,500 - $213,999): 361 homes
      - Class 3 (>= $214,000)        : 367 homes
    """
    t1, t2, t3 = PRICE_THRESHOLDS
    tiers = np.where(y < t1, 0, np.where(y < t2, 1, np.where(y < t3, 2, 3)))
    return pd.Series(tiers, index=y.index, name="PriceClass")
