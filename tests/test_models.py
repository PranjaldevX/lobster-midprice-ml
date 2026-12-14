"""Unit tests for classical models, PyTorch MLP checkpoint reload, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lob_ml.config import BoostingConfig, LogisticConfig, MlpConfig
from lob_ml.evaluate import compute_classification_metrics
from lob_ml.models import ModelPredictions, fit_boosting, fit_logistic, fit_majority, predict_sklearn
from lob_ml.neural import load_mlp_bundle, predict_mlp, train_mlp_and_save
from lob_ml.utils import set_seed


def _toy_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_tr = rng.normal(size=(300, 6))
    y_tr = np.where(X_tr[:, 0] > 0.4, 2, np.where(X_tr[:, 0] < -0.4, 0, 1)).astype(np.int64)
    X_va = rng.normal(size=(120, 6))
    y_va = np.where(X_va[:, 0] > 0.4, 2, np.where(X_va[:, 0] < -0.4, 0, 1)).astype(np.int64)
    return X_tr, y_tr, X_va, y_va


def test_classical_model_interfaces_and_probability_order() -> None:
    X_tr, y_tr, X_va, _ = _toy_data()

    maj, _ = fit_majority(X_tr, y_tr, seed=42)
    log, _ = fit_logistic(X_tr, y_tr, LogisticConfig(), seed=42)
    bst, _ = fit_boosting(X_tr, y_tr, BoostingConfig(max_iter=20), balance=True, seed=42)

    for est in (maj, log, bst):
        preds = predict_sklearn(est, X_va)
        assert preds.y_pred.shape == (len(X_va),)
        assert set(np.unique(preds.y_pred)).issubset({0, 1, 2})
        assert preds.y_proba is not None
        assert preds.y_proba.shape == (len(X_va), 3)
        assert np.allclose(preds.y_proba.sum(axis=1), 1.0, atol=1e-6)


def test_mlp_train_save_and_reload_exact_match(tmp_path: Path) -> None:
    set_seed(42)
    X_tr, y_tr, X_va, y_va = _toy_data()
    fnames = [f"f{i}" for i in range(6)]
    mlp_cfg = MlpConfig(hidden=[16, 8], dropout=0.1, lr=1e-2, batch_size=64, epochs=5, patience=3, device="cpu")

    bundle = train_mlp_and_save(
        X_tr,
        y_tr,
        X_va,
        y_va,
        feature_names=fnames,
        mlp_cfg=mlp_cfg,
        balance=True,
        seed=42,
        models_dir=tmp_path,
    )
    assert all(np.isfinite(row["train_loss"]) and np.isfinite(row["valid_loss"]) for row in bundle.history)

    p_live = predict_mlp(bundle.model, bundle.scaler, X_va, bundle.device)
    reloaded_model, reloaded_scaler, meta, dev = load_mlp_bundle(tmp_path, "cpu")
    p_reload = predict_mlp(reloaded_model, reloaded_scaler, X_va, dev)

    assert meta["feature_names"] == fnames
    assert np.array_equal(p_live.y_pred, p_reload.y_pred)
    assert np.allclose(p_live.y_proba, p_reload.y_proba, atol=1e-6)


def test_metric_calculation_matches_manual_values() -> None:
    # Perfect classifier -> 1.0
    y_true = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    perfect = ModelPredictions(
        y_pred=y_true.copy(),
        y_proba=np.eye(3, dtype=np.float64)[y_true],
        elapsed_seconds=0.01,
    )
    rec_perf = compute_classification_metrics(
        y_true,
        perfect,
        model_id="perf",
        split_name="test",
        feature_set="full",
        horizon=20,
        seed=42,
        cfg_hash="abc",
        balanced_training=False,
    )
    assert rec_perf["accuracy"] == pytest.approx(1.0)
    assert rec_perf["macro_f1"] == pytest.approx(1.0)
    assert rec_perf["balanced_accuracy"] == pytest.approx(1.0)

    # Known non-perfect confusion matrix:
    # True: [0, 0, 1, 1, 2, 2]
    # Pred: [0, 1, 1, 1, 2, 0]
    # Class 0: TP=1, FP=1, FN=1 -> F1 = 0.5
    # Class 1: TP=2, FP=1, FN=0 -> P=2/3, R=1.0 -> F1 = 0.8
    # Class 2: TP=1, FP=0, FN=1 -> P=1.0, R=0.5 -> F1 = 2/3
    y_true_manual = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 2, 0], dtype=np.int64)
    rec = compute_classification_metrics(
        y_true_manual,
        ModelPredictions(y_pred=y_pred, y_proba=None, elapsed_seconds=0.01),
        model_id="manual",
        split_name="test",
        feature_set="full",
        horizon=20,
        seed=42,
        cfg_hash="abc",
        balanced_training=False,
    )
    expected_macro_f1 = (0.5 + 0.8 + (2.0 / 3.0)) / 3.0
    expected_bal_acc = (0.5 + 1.0 + 0.5) / 3.0
    assert rec["accuracy"] == pytest.approx(4.0 / 6.0)
    assert rec["macro_f1"] == pytest.approx(expected_macro_f1)
    assert rec["balanced_accuracy"] == pytest.approx(expected_bal_acc)
    assert rec["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
