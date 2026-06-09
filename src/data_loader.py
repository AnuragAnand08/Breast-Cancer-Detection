"""
data_loader.py
==============
Load and validate the Breast Cancer Wisconsin Diagnostic Dataset.
Supports loading from sklearn (default) or a local CSV file.
"""

import os
import logging
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from config import DATA_RAW, CLASS_NAMES

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_from_sklearn() -> pd.DataFrame:
    """
    Load the WBCD dataset directly from scikit-learn.

    Returns
    -------
    pd.DataFrame
        569 × 32 DataFrame (30 features + target + diagnosis label).
    """
    raw = load_breast_cancer()
    df  = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"]    = raw.target                          # 0=Malignant, 1=Benign
    df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
    logger.info(f"Dataset loaded from sklearn — shape: {df.shape}")
    return df


def load_from_csv(filepath: str | None = None) -> pd.DataFrame:
    """
    Load dataset from a local CSV file.
    Falls back to sklearn if file not found.

    Parameters
    ----------
    filepath : str, optional
        Path to CSV file. Defaults to data/raw/breast_cancer.csv.
    """
    if filepath is None:
        filepath = os.path.join(DATA_RAW, "breast_cancer.csv")

    if not os.path.exists(filepath):
        logger.warning(f"CSV not found at {filepath} — falling back to sklearn.")
        return load_from_sklearn()

    df = pd.read_csv(filepath)
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)
    if "Unnamed: 32" in df.columns:
        df.drop(columns=["Unnamed: 32"], inplace=True)

    # Encode diagnosis: M → 0, B → 1
    if df["diagnosis"].dtype == object:
        df["target"]    = df["diagnosis"].map({"M": 0, "B": 1})
        df["diagnosis"] = df["diagnosis"].map({"M": "Malignant", "B": "Benign"})

    logger.info(f"Dataset loaded from CSV — shape: {df.shape}")
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Run basic sanity checks on the loaded DataFrame."""
    assert df.shape[0] > 0,         "Dataset is empty."
    assert "target" in df.columns,  "Missing 'target' column."
    assert df.isnull().sum().sum() == 0, f"Found {df.isnull().sum().sum()} missing values."
    logger.info("Dataset validation passed ✓")
    logger.info(f"  Samples  : {df.shape[0]}")
    logger.info(f"  Features : {df.shape[1] - 2}")
    logger.info(f"  Classes  : {df['diagnosis'].value_counts().to_dict()}")


def get_feature_names(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (excludes target/diagnosis)."""
    return [c for c in df.columns if c not in ("target", "diagnosis")]


def load_data(source: str = "sklearn", filepath: str | None = None) -> pd.DataFrame:
    """
    Main entry point for loading data.

    Parameters
    ----------
    source : {'sklearn', 'csv'}
    filepath : str, optional — CSV path when source='csv'
    """
    df = load_from_sklearn() if source == "sklearn" else load_from_csv(filepath)
    validate_dataset(df)
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(f"\nFeature names ({len(get_feature_names(df))}):")
    print(get_feature_names(df))
