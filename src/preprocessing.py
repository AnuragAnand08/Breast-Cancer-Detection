"""
preprocessing.py
================
Feature engineering, scaling, and train/test splitting.
Ensures zero data leakage through fit-on-train-only scaling.
"""

import numpy as np
import pandas as pd
import joblib
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler

from config import RANDOM_STATE, TEST_SIZE, MODELS_DIR

logger = logging.getLogger(__name__)


def get_features_target(df: pd.DataFrame):
    """Split DataFrame into feature matrix X and target vector y."""
    drop_cols = ["target", "diagnosis"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    return df[feature_cols].copy(), df["target"].copy()


def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = TEST_SIZE,
               random_state: int = RANDOM_STATE):
    """
    Stratified 80/20 train-test split.
    Preserves class proportions in both subsets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    logger.info(f"Split → Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Fit StandardScaler on train ONLY, transform both sets.
    Saves the fitted scaler to models/scaler.pkl.

    Returns
    -------
    X_train_sc, X_test_sc : np.ndarray
    scaler : fitted StandardScaler
    """
    scaler       = StandardScaler()
    X_train_sc   = scaler.fit_transform(X_train)
    X_test_sc    = scaler.transform(X_test)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    logger.info("Scaler fitted and saved to models/scaler.pkl")
    return X_train_sc, X_test_sc, scaler


def preprocess(df: pd.DataFrame) -> dict:
    """
    Full preprocessing pipeline.

    Returns
    -------
    dict with keys: X_train, X_test, y_train, y_test,
                    scaler, feature_names, X_train_raw, X_test_raw
    """
    X, y = get_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_sc, X_test_sc, scaler    = scale_features(X_train, X_test)

    return {
        "X_train":       X_train_sc,
        "X_test":        X_test_sc,
        "y_train":       y_train.values,
        "y_test":        y_test.values,
        "scaler":        scaler,
        "feature_names": list(X.columns),
        "X_train_raw":   X_train,
        "X_test_raw":    X_test,
    }
