"""
predict.py
==========
Inference module — load a saved model and predict on new data.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer

from config import MODELS_DIR


def load_artifacts(model_name: str = "best_logistic_regression"):
    """Load a trained model and its scaler from disk."""
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    model_path  = os.path.join(MODELS_DIR, f"{model_name}.pkl")

    if not os.path.exists(scaler_path):
        raise FileNotFoundError("Scaler not found. Run training pipeline first.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path), joblib.load(scaler_path)


def predict_single(feature_values: list | np.ndarray,
                   model_name: str = "best_logistic_regression") -> dict:
    """
    Predict a single sample.

    Parameters
    ----------
    feature_values : list of 30 float values in sklearn feature order
    model_name     : name of the saved .pkl model (without extension)

    Returns
    -------
    dict : prediction, confidence, probabilities
    """
    model, scaler = load_artifacts(model_name)
    X = np.array(feature_values).reshape(1, -1)
    X_sc = scaler.transform(X)
    pred = model.predict(X_sc)[0]
    prob = model.predict_proba(X_sc)[0]

    return {
        "prediction":     "Benign" if pred == 1 else "Malignant",
        "confidence":     round(float(max(prob)) * 100, 2),
        "prob_malignant": round(float(prob[0]) * 100, 2),
        "prob_benign":    round(float(prob[1]) * 100, 2),
        "model_used":     model_name,
    }


def predict_batch(df: pd.DataFrame,
                  feature_names: list,
                  model_name: str = "best_logistic_regression") -> pd.DataFrame:
    """
    Predict a batch of samples.

    Parameters
    ----------
    df            : DataFrame with feature columns
    feature_names : ordered list of feature column names
    model_name    : saved model name

    Returns
    -------
    pd.DataFrame with appended prediction columns
    """
    model, scaler = load_artifacts(model_name)
    X    = df[feature_names].values
    X_sc = scaler.transform(X)
    preds = model.predict(X_sc)
    probs = model.predict_proba(X_sc)

    result = df.copy()
    result["predicted_label"]    = ["Benign" if p==1 else "Malignant" for p in preds]
    result["prob_malignant_%"]   = (probs[:,0] * 100).round(2)
    result["prob_benign_%"]      = (probs[:,1] * 100).round(2)
    return result


if __name__ == "__main__":
    # Demo: predict on a test sample from the dataset
    raw   = load_breast_cancer()
    names = raw.feature_names.tolist()
    sample_values = raw.data[0].tolist()   # first sample

    try:
        result = predict_single(sample_values)
        print("\n── Single Prediction Result ──")
        for k, v in result.items():
            print(f"  {k:<22}: {v}")
    except FileNotFoundError as e:
        print(f"[INFO] {e}")
        print("[INFO] Run 'python main.py' first to train and save models.")
