"""
test_pipeline.py
================
Unit tests for the Breast Cancer Detection ML Pipeline.
Run: pytest tests/ -v --cov=src
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


# ── Fixtures ──────────────────────────────────────────
@pytest.fixture(scope="module")
def raw_df():
    from data_loader import load_data
    return load_data()


@pytest.fixture(scope="module")
def preprocessed(raw_df):
    from preprocessing import preprocess
    return preprocess(raw_df)


@pytest.fixture(scope="module")
def trained_models(preprocessed):
    from models import get_models, train_all
    models  = get_models()
    trained = train_all(models, preprocessed["X_train"], preprocessed["y_train"])
    return trained


# ── Data Loader Tests ─────────────────────────────────
class TestDataLoader:
    def test_shape(self, raw_df):
        assert raw_df.shape == (569, 32), f"Expected (569, 32), got {raw_df.shape}"

    def test_no_missing(self, raw_df):
        assert raw_df.isnull().sum().sum() == 0

    def test_target_values(self, raw_df):
        assert set(raw_df["target"].unique()) == {0, 1}

    def test_diagnosis_column(self, raw_df):
        assert set(raw_df["diagnosis"].unique()) == {"Malignant", "Benign"}

    def test_feature_count(self, raw_df):
        feature_cols = [c for c in raw_df.columns if c not in ("target","diagnosis")]
        assert len(feature_cols) == 30


# ── Preprocessing Tests ───────────────────────────────
class TestPreprocessing:
    def test_train_test_sizes(self, preprocessed):
        n_train = len(preprocessed["y_train"])
        n_test  = len(preprocessed["y_test"])
        assert n_train + n_test == 569
        assert 0.18 <= n_test / 569 <= 0.22    # ~20%

    def test_scaling_mean(self, preprocessed):
        mean = preprocessed["X_train"].mean()
        assert abs(mean) < 0.01, f"Train mean should be ~0, got {mean:.4f}"

    def test_scaling_std(self, preprocessed):
        std = preprocessed["X_train"].std()
        assert 0.99 < std < 1.01, f"Train std should be ~1, got {std:.4f}"

    def test_feature_count(self, preprocessed):
        assert preprocessed["X_train"].shape[1] == 30
        assert preprocessed["X_test"].shape[1]  == 30

    def test_stratification(self, preprocessed):
        train_ratio = preprocessed["y_train"].mean()
        test_ratio  = preprocessed["y_test"].mean()
        assert abs(train_ratio - test_ratio) < 0.02, "Class ratios differ > 2%"


# ── Model Tests ───────────────────────────────────────
class TestModels:
    def test_all_models_trained(self, trained_models):
        expected = {"Logistic Regression", "Random Forest", "SVM", "KNN"}
        trained  = set(trained_models.keys())
        assert expected.issubset(trained), f"Missing: {expected - trained}"

    def test_predict_shape(self, trained_models, preprocessed):
        from models import predict
        for name, model in trained_models.items():
            y_pred, y_prob = predict(model, preprocessed["X_test"])
            n = len(preprocessed["y_test"])
            assert len(y_pred) == n, f"{name}: pred shape mismatch"
            assert len(y_prob) == n, f"{name}: prob shape mismatch"

    def test_predict_values(self, trained_models, preprocessed):
        from models import predict
        for name, model in trained_models.items():
            y_pred, y_prob = predict(model, preprocessed["X_test"])
            assert set(y_pred).issubset({0,1}), f"{name}: unexpected pred values"
            assert y_prob.min() >= 0.0,         f"{name}: prob < 0"
            assert y_prob.max() <= 1.0,         f"{name}: prob > 1"

    def test_accuracy_threshold(self, trained_models, preprocessed):
        from models import predict
        from sklearn.metrics import accuracy_score
        for name, model in trained_models.items():
            y_pred, _ = predict(model, preprocessed["X_test"])
            acc = accuracy_score(preprocessed["y_test"], y_pred)
            assert acc >= 0.90, f"{name}: accuracy {acc:.4f} below 90% threshold"


# ── Evaluation Tests ──────────────────────────────────
class TestEvaluation:
    def test_metrics_range(self, trained_models, preprocessed):
        from models  import predict
        from evaluate import compute_metrics
        for name, model in trained_models.items():
            y_pred, y_prob = predict(model, preprocessed["X_test"])
            metrics = compute_metrics(preprocessed["y_test"], y_pred, y_prob)
            for k, v in metrics.items():
                assert 0.0 <= v <= 1.0, f"{name} {k} = {v} out of [0,1]"

    def test_roc_auc_above_baseline(self, trained_models, preprocessed):
        from models  import predict
        from sklearn.metrics import roc_auc_score
        for name, model in trained_models.items():
            _, y_prob = predict(model, preprocessed["X_test"])
            auc = roc_auc_score(preprocessed["y_test"], y_prob)
            assert auc >= 0.95, f"{name}: ROC-AUC {auc:.4f} below 0.95"
