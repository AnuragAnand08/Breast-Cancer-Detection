"""
evaluate.py
===========
Model evaluation: metrics, confusion matrix, ROC curves,
feature importance, and model comparison plots.
All plots are saved to images/results/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    classification_report,
)
from config import IMAGES_DIR, CLASS_NAMES, FIG_DPI

os.makedirs(IMAGES_DIR, exist_ok=True)

COLORS = ["#E63946","#2196F3","#4CAF50","#FF9800","#9C27B0"]
PALETTE = {"Malignant": "#E63946", "Benign": "#2196F3"}


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "Accuracy":  round(accuracy_score(y_true, y_pred),  4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred,    zero_division=0), 4),
        "F1-Score":  round(f1_score(y_true, y_pred,        zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_true, y_prob),  4),
    }


def evaluate_all(trained: dict, X_test, y_test, predict_fn) -> pd.DataFrame:
    """Evaluate all models and return a summary DataFrame."""
    results = {}
    for name, model in trained.items():
        y_pred, y_prob = predict_fn(model, X_test)
        results[name]  = compute_metrics(y_test, y_pred, y_prob)
        print(f"\n── {name} ──")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
    print("\n── Summary ──"); print(df.to_string())
    return df


def plot_confusion_matrices(trained, X_test, y_test, predict_fn):
    n = len(trained); ncols = min(3, n); nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows))
    axes = np.array(axes).flatten()
    fig.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight="bold")
    for i, (name, model) in enumerate(trained.items()):
        y_pred, _ = predict_fn(model, X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=2, linecolor="white",
                    annot_kws={"size":14,"weight":"bold"}, ax=axes[i])
        axes[i].set_title(name, fontweight="bold")
        axes[i].set(ylabel="True Label", xlabel="Predicted Label")
        for j in range(len(CLASS_NAMES)):
            axes[i].add_patch(plt.Rectangle((j,j),1,1,fill=False,edgecolor="#4CAF50",lw=3))
    for j in range(len(trained), len(axes)): axes[j].set_visible(False)
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight"); plt.close()
    print(f"[SAVED] {path}")


def plot_roc_curves(trained, X_test, y_test, predict_fn):
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, (name, model) in enumerate(trained.items()):
        _, y_prob = predict_fn(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=COLORS[i%len(COLORS)], lw=2.5,
                label=f"{name}  (AUC = {auc:.4f})")
        ax.fill_between(fpr, tpr, alpha=0.04, color=COLORS[i%len(COLORS)])
    ax.plot([0,1],[0,1],"k--",lw=1.5,label="Random Classifier")
    ax.set(xlim=[-0.01,1.01], ylim=[-0.01,1.05],
           xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC-AUC Curves — All Models")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "roc_auc_curves.png")
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight"); plt.close()
    print(f"[SAVED] {path}")


def plot_model_comparison(summary_df: pd.DataFrame):
    metrics = ["Accuracy","Precision","Recall","F1-Score","ROC-AUC"]
    x = np.arange(len(summary_df)); w = 0.15
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, metric in enumerate(metrics):
        offset = (i - len(metrics)/2 + 0.5) * w
        bars = ax.bar(x+offset, summary_df[metric], w, label=metric,
                      color=COLORS[i%len(COLORS)], alpha=0.85, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x()+b.get_width()/2, h+0.003, f"{h:.3f}",
                    ha="center", fontsize=7, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(summary_df.index, rotation=15, ha="right")
    ax.set(ylabel="Score", title="Model Performance Comparison", ylim=[0,1.13])
    ax.legend(loc="lower right"); ax.spines[["top","right"]].set_visible(False)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "model_comparison.png")
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight"); plt.close()
    print(f"[SAVED] {path}")


def plot_feature_importance(trained, feature_names, top_n=20):
    tree_models = {n:m for n,m in trained.items() if hasattr(m,"feature_importances_")}
    if not tree_models: return
    fig, axes = plt.subplots(1, len(tree_models), figsize=(10*len(tree_models), 7))
    if len(tree_models)==1: axes=[axes]
    for ax, (name, model) in zip(axes, tree_models.items()):
        imp  = model.feature_importances_
        idx  = np.argsort(imp)[::-1][:top_n]
        cols = plt.cm.RdYlGn(np.linspace(0.2,0.9,top_n))[::-1]
        ax.barh(range(top_n), imp[idx][::-1], color=cols[::-1])
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in idx][::-1], fontsize=9)
        ax.set(xlabel="Importance Score", title=f"Feature Importance — {name}")
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "feature_importance.png")
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight"); plt.close()
    print(f"[SAVED] {path}")
