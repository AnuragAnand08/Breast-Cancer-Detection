#!/usr/bin/env python3
"""
main.py — Breast Cancer Detection Pipeline Orchestrator
========================================================
Usage:
    python main.py                        # full pipeline
    python main.py --skip-eda             # skip EDA plots
    python main.py --skip-tune            # skip GridSearchCV
    python main.py --skip-eda --skip-tune # train + eval only (~15s)
"""

import sys
import os
import argparse

# ── Make src/ importable ──────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from utils        import setup_logging, print_banner, save_summary, get_timestamp
from data_loader  import load_data
from preprocessing import preprocess
from models       import get_models, train_all, predict, save_all_models
from evaluate     import evaluate_all, plot_confusion_matrices, plot_roc_curves, \
                         plot_model_comparison, plot_feature_importance
from eda          import run_eda
from tune         import tune_all, plot_tuning_comparison
from config       import MODELS_DIR, IMAGES_DIR
import joblib, os


def parse_args():
    p = argparse.ArgumentParser(description="Breast Cancer Detection Pipeline")
    p.add_argument("--skip-eda",     action="store_true", help="Skip EDA visualisations")
    p.add_argument("--skip-tune",    action="store_true", help="Skip GridSearchCV tuning")
    p.add_argument("--data-source",  default="sklearn",   help="'sklearn' or 'csv'")
    p.add_argument("--csv-path",     default=None,        help="Path to CSV (if --data-source=csv)")
    return p.parse_args()


def main():
    args   = parse_args()
    logger = setup_logging()

    print_banner("BREAST CANCER DETECTION — ML PIPELINE v1.0.0")

    # ── Step 1: Load Data ─────────────────────────────
    print_banner("Step 1 / 5 — Data Loading")
    df = load_data(source=args.data_source, filepath=args.csv_path)

    # ── Step 2: EDA ───────────────────────────────────
    if not args.skip_eda:
        print_banner("Step 2 / 5 — Exploratory Data Analysis")
        run_eda(df)
    else:
        logger.info("EDA skipped (--skip-eda)")

    # ── Step 3: Preprocessing ─────────────────────────
    print_banner("Step 3 / 5 — Preprocessing")
    data = preprocess(df)

    # ── Step 4: Train + Evaluate ──────────────────────
    print_banner("Step 4 / 5 — Model Training & Evaluation")
    models  = get_models()
    trained = train_all(models, data["X_train"], data["y_train"])
    summary = evaluate_all(trained, data["X_test"], data["y_test"], predict)

    plot_confusion_matrices(trained, data["X_test"], data["y_test"], predict)
    plot_roc_curves(trained, data["X_test"], data["y_test"], predict)
    plot_model_comparison(summary)
    plot_feature_importance(trained, data["feature_names"])

    best_name = summary["ROC-AUC"].idxmax()
    logger.info(f"Best baseline model: {best_name} (ROC-AUC={summary.loc[best_name,'ROC-AUC']:.4f})")

    # ── Step 5: Hyperparameter Tuning ─────────────────
    if not args.skip_tune:
        print_banner("Step 5 / 5 — Hyperparameter Tuning (GridSearchCV)")
        best_models, tune_summary = tune_all(data["X_train"], data["y_train"], save=True)
        plot_tuning_comparison(tune_summary)

        final_summary = evaluate_all(best_models, data["X_test"], data["y_test"], predict)
        best_tuned    = final_summary["ROC-AUC"].idxmax()
        logger.info(f"Best tuned model: {best_tuned} (ROC-AUC={final_summary.loc[best_tuned,'ROC-AUC']:.4f})")
        save_summary(final_summary, f"outputs/results_{get_timestamp()}.csv")
    else:
        save_all_models(trained)
        joblib.dump(data["scaler"], os.path.join(MODELS_DIR, "scaler.pkl"))
        logger.info("Tuning skipped — baseline models saved.")
        save_summary(summary, f"outputs/results_{get_timestamp()}.csv")

    print_banner("Pipeline Complete!")
    print("  • Plots  → images/results/")
    print("  • Models → models/")
    print("  • App    → streamlit run app/streamlit_app.py")
    print()


if __name__ == "__main__":
    main()
