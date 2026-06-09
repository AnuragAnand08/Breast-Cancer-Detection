"""
eda.py
======
Exploratory Data Analysis — 7 plot types saved to images/results/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

from config import IMAGES_DIR, CLASS_COLORS, FIG_DPI

os.makedirs(IMAGES_DIR, exist_ok=True)
PALETTE = CLASS_COLORS


def plot_class_distribution(df):
    counts = df["diagnosis"].value_counts()
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    fig.suptitle("Class Distribution", fontsize=14, fontweight="bold")
    axes[0].bar(counts.index, counts.values,
                color=[PALETTE[k] for k in counts.index], edgecolor="white", width=0.5)
    for i,v in enumerate(counts.values):
        axes[0].text(i, v+4, str(v), ha="center", fontweight="bold")
    axes[0].set_title("Count"); axes[0].spines[["top","right"]].set_visible(False)
    axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
                colors=[PALETTE[k] for k in counts.index],
                startangle=140, wedgeprops={"edgecolor":"white","linewidth":2})
    axes[1].set_title("Proportion")
    plt.tight_layout()
    _save("class_distribution.png")


def plot_correlation_heatmap(df):
    feat_cols = [c for c in df.columns if c not in ("target","diagnosis")]
    corr = df[feat_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(20,16))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".1f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, linewidths=0.5, linecolor="white",
                annot_kws={"size":7}, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8); plt.tight_layout()
    _save("correlation_heatmap.png")


def plot_feature_distributions(df):
    mean_feats = [c for c in df.columns if "mean" in c][:10]
    fig, axes = plt.subplots(2,5,figsize=(20,8)); axes=axes.flatten()
    fig.suptitle("Feature Distributions by Diagnosis", fontsize=14, fontweight="bold")
    for i, feat in enumerate(mean_feats):
        for label, color in PALETTE.items():
            sub = df[df["diagnosis"]==label][feat]
            axes[i].hist(sub, bins=25, alpha=0.6, color=color, label=label, edgecolor="white", lw=0.3)
        axes[i].set_title(feat.replace(" (mean)","").title(), fontsize=9, fontweight="bold")
        axes[i].spines[["top","right"]].set_visible(False)
        if i==0: axes[i].legend(fontsize=8)
    plt.tight_layout(); _save("feature_distributions.png")


def plot_boxplots(df):
    mean_feats = [c for c in df.columns if "mean" in c][:10]
    fig, axes = plt.subplots(2,5,figsize=(20,8)); axes=axes.flatten()
    fig.suptitle("Boxplots — Mean Features vs. Diagnosis", fontsize=14, fontweight="bold")
    for i, feat in enumerate(mean_feats):
        data_g = [df[df["diagnosis"]==d][feat].values for d in ["Malignant","Benign"]]
        bp = axes[i].boxplot(data_g, patch_artist=True, medianprops={"color":"white","linewidth":2})
        for patch, c in zip(bp["boxes"], PALETTE.values()):
            patch.set_facecolor(c); patch.set_alpha(0.8)
        axes[i].set_xticklabels(["Malignant","Benign"], fontsize=9)
        axes[i].set_title(feat.replace(" (mean)","").title(), fontsize=9, fontweight="bold")
        axes[i].spines[["top","right"]].set_visible(False)
    plt.tight_layout(); _save("boxplots.png")


def plot_violin(df):
    feats = [c for c in ["mean radius","mean perimeter","mean area","mean concavity","mean compactness","mean concave points"] if c in df.columns]
    fig, axes = plt.subplots(2,3,figsize=(16,9)); axes=axes.flatten()
    fig.suptitle("Violin Plots — Key Features", fontsize=14, fontweight="bold")
    for i, feat in enumerate(feats[:6]):
        sns.violinplot(data=df, x="diagnosis", y=feat, palette=PALETTE, inner="box", ax=axes[i], linewidth=1.5)
        axes[i].set_title(feat.title(), fontsize=10, fontweight="bold"); axes[i].set_xlabel("")
        axes[i].spines[["top","right"]].set_visible(False)
    plt.tight_layout(); _save("violin_plots.png")


def plot_pairplot(df):
    top5 = [c for c in ["mean radius","mean texture","mean perimeter","mean area","mean concavity"] if c in df.columns]
    g = sns.pairplot(df[top5+["diagnosis"]], hue="diagnosis", palette=PALETTE,
                     diag_kind="kde", plot_kws={"alpha":0.4,"s":20})
    g.fig.suptitle("Pairplot — Top 5 Mean Features", y=1.01, fontsize=14, fontweight="bold")
    _save("pairplot.png", fig=g.fig)


def run_eda(df):
    """Run all EDA plots."""
    print("[EDA] Running full analysis...")
    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)
    plot_boxplots(df)
    plot_violin(df)
    plot_pairplot(df)
    print("[EDA] Complete — plots saved to images/results/")


def _save(name, fig=None):
    path = os.path.join(IMAGES_DIR, name)
    (fig or plt).savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[SAVED] {path}")
