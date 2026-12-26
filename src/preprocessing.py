"""
preprocessing.py
-----------------
Data loading, target construction, and feature engineering for the
housing price classification task (ID3 / Entropy Decision Tree).

This module reproduces the preprocessing steps from the original
Colab notebook, adapted to run locally (no google.colab dependency).
"""

import pandas as pd

LUXURY_FLOORS = ["Çatı Katı", "Dubleks", "Bahçe Katı", "Teras"]


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """Load the raw real-estate listings CSV."""
    return pd.read_csv(csv_path)


def add_price_category(df: pd.DataFrame, n_bins: int = 3) -> pd.DataFrame:
    """
    Convert the continuous `Price` column into a categorical target
    using quantile binning (equal-frequency bins).

    Produces labels: Low, Medium, High (for n_bins=3).
    The original `Price` column is dropped after binning so it cannot
    leak into the feature set.
    """
    df = df.copy()
    labels = ["Low", "Medium", "High"][:n_bins]
    df["PriceCategory"] = pd.qcut(df["Price"], q=n_bins, labels=labels)
    df = df.drop(columns=["Price"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features used by the final ID3 model:

    - NetToGrossRatio: usable area ratio (NetSqm / GrossSqm)
    - TotalRooms: Room + LivingRoom
    - IsLuxuryFloor: binary flag for premium floor types
      (e.g. penthouse, duplex, garden floor, terrace)
    """
    df = df.copy()
    df["NetToGrossRatio"] = df["NetSqm"] / df["GrossSqm"]
    df["TotalRooms"] = df["Room"] + df["LivingRoom"]
    df["IsLuxuryFloor"] = df["Floor"].apply(
        lambda x: 1 if str(x) in LUXURY_FLOORS else 0
    )
    return df


def encode_features(df: pd.DataFrame, target_col: str = "PriceCategory"):
    """
    Split into X / y and one-hot encode categorical features.
    Returns (X, y).
    """
    X = pd.get_dummies(df.drop(columns=[target_col]))
    y = df[target_col]
    return X, y


def build_dataset(csv_path: str, use_feature_engineering: bool = True):
    """
    Full pipeline: load -> bin target -> engineer features -> encode.
    Returns (X, y) ready for train/val/test split.
    """
    df = load_raw_data(csv_path)
    df = add_price_category(df)
    if use_feature_engineering:
        df = engineer_features(df)
    return encode_features(df)
