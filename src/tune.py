"""
tune.py
=======
Hyperparameter optimisation via GridSearchCV with stratified k-fold CV.
Saves best models to models/ directory.
"""

import os
import time
import logging
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False

from config import RANDOM_STATE, CV_FOLDS, SCORING, MODELS_DIR, IMAGES_DIR

logger  = logging.getLogger(__name__)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)


def get_param_grids() -> dict:
    grids = {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=10_000, random_state=RANDOM_STATE),
            "params": {"C":[0.01,0.1,1,10,100], "solver":["lbfgs","liblinear"]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "params": {"n_estimators":[100,200,300],"max_depth":[None,5,10],"max_features":["sqrt","log2"]},
        },
        "SVM": {
            "estimator": SVC(probability=True, random_state=RANDOM_STATE),
            "params": {"C":[0.1,1,10,100],"kernel":["rbf","linear"],"gamma":["scale","auto"]},
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "params": {"n_neighbors":[3,5,7,9,11],"weights":["uniform","distance"],"metric":["euclidean","manhattan"]},
        },
    }
    if XGBOOST_OK:
        grids["XGBoost"] = {
            "estimator": XGBClassifier(eval_metric="logloss",random_state=RANDOM_STATE,n_jobs=-1,verbosity=0),
            "params": {"n_estimators":[100,200,300],"max_depth":[3,4,6],"learning_rate":[0.01,0.1,0.2]},
        }
    return grids


def tune_all(X_train, y_train, save: bool = True) -> tuple[dict, pd.DataFrame]:
    """Run GridSearchCV for all models. Returns best_models dict and summary DataFrame."""
    cv    = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    grids = get_param_grids()
    best_models, rows = {}, []

    for name, cfg in grids.items():
        logger.info(f"Tuning {name}...")
        t0 = time.time()
        gs = GridSearchCV(cfg["estimator"], cfg["params"], cv=cv,
                          scoring=SCORING, n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        elapsed = time.time() - t0
        best_models[name] = gs.best_estimator_
        rows.append({"Model": name, "Best ROC-AUC": round(gs.best_score_,4),
                     "Best Params": str(gs.best_params_), "Time (s)": round(elapsed,1)})
        logger.info(f"  {name}: {gs.best_score_:.4f} in {elapsed:.1f}s")

    summary = pd.DataFrame(rows).sort_values("Best ROC-AUC", ascending=False)
    if save:
        for name, model in best_models.items():
            safe = name.lower().replace(" ","_")
            joblib.dump(model, os.path.join(MODELS_DIR, f"best_{safe}.pkl"))
    return best_models, summary


def plot_tuning_comparison(summary_df: pd.DataFrame):
    colors = ["#E63946","#2196F3","#4CAF50","#FF9800","#9C27B0"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(summary_df["Model"], summary_df["Best ROC-AUC"],
                   color=colors[:len(summary_df)], edgecolor="white", height=0.5)
    for b in bars:
        w = b.get_width()
        ax.text(w+0.001, b.get_y()+b.get_height()/2, f"{w:.4f}",
                va="center", fontsize=10, fontweight="bold")
    ax.set(xlim=[0,1.08], xlabel="Best CV ROC-AUC",
           title="Model Comparison After Hyperparameter Tuning")
    ax.spines[["top","right"]].set_visible(False); ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "tuning_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[SAVED] {path}")
