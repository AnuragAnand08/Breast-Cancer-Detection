"""
models.py
=========
Model definitions, training, and persistence.
Supports: Logistic Regression, Random Forest, SVM, KNN, XGBoost.
"""

import os
import logging
import numpy as np
import joblib
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.svm           import SVC
from sklearn.neighbors     import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False

from config import RANDOM_STATE, MODELS_DIR

logger = logging.getLogger(__name__)


def get_models() -> dict:
    """Return a dict of {name: estimator} with default hyperparameters."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=10_000, C=1.0, solver="lbfgs", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(
            kernel="rbf", C=1.0, gamma="scale",
            probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    if XGBOOST_OK:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=-1, verbosity=0)
    return models


def train_all(models: dict, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Train every model and return the fitted dict."""
    trained = {}
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
        logger.info(f"  {name} — Done ✓")
    return trained


def predict(model, X: np.ndarray):
    """Return (y_pred, y_prob) for a fitted model."""
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        d = model.decision_function(X)
        y_prob = (d - d.min()) / (d.max() - d.min() + 1e-9)
    return y_pred, y_prob


def save_model(model, name: str) -> str:
    """Save a single model to models/<name>.pkl."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    safe = name.lower().replace(" ", "_")
    path = os.path.join(MODELS_DIR, f"{safe}.pkl")
    joblib.dump(model, path)
    logger.info(f"Saved: {path}")
    return path


def save_all_models(trained: dict) -> None:
    """Persist all trained models to disk."""
    for name, model in trained.items():
        save_model(model, name)


def load_model(name: str):
    """Load a model by display name."""
    safe = name.lower().replace(" ", "_")
    path = os.path.join(MODELS_DIR, f"{safe}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)
