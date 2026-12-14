"""Baseline and classical tabular models (Majority, Logistic Regression, HistGradientBoosting)."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lob_ml.config import BoostingConfig, LogisticConfig


@dataclass
class ModelPredictions:
    y_pred: np.ndarray
    y_proba: np.ndarray | None
    elapsed_seconds: float
    warnings: list[str] = field(default_factory=list)


def _align_proba_columns(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Align model probability columns to fixed [0, 1, 2] (DOWN, FLAT, UP) order."""
    if list(classes) == [0, 1, 2]:
        aligned = np.asarray(proba, dtype=np.float64)
    else:
        aligned = np.zeros((proba.shape[0], 3), dtype=np.float64)
        for col_idx, cls_id in enumerate(classes):
            cls_int = int(cls_id)
            if 0 <= cls_int <= 2:
                aligned[:, cls_int] = proba[:, col_idx]
    return aligned


def predict_sklearn(estimator: Any, X: np.ndarray, *, train_warnings: list[str] | None = None) -> ModelPredictions:
    """Run inference with a fitted scikit-learn estimator and return aligned predictions."""
    t0 = time.perf_counter()
    y_pred = np.asarray(estimator.predict(X), dtype=np.int64)
    y_proba: np.ndarray | None = None
    if hasattr(estimator, "predict_proba"):
        raw_proba = estimator.predict_proba(X)
        classes = getattr(estimator, "classes_", np.array([0, 1, 2]))
        y_proba = _align_proba_columns(raw_proba, np.asarray(classes))
    elapsed = time.perf_counter() - t0
    return ModelPredictions(
        y_pred=y_pred,
        y_proba=y_proba,
        elapsed_seconds=elapsed,
        warnings=list(train_warnings or []),
    )


def fit_majority(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> tuple[DummyClassifier, list[str]]:
    """Fit train-only most-frequent-class baseline."""
    model = DummyClassifier(strategy="most_frequent", random_state=seed)
    model.fit(X_train, y_train)
    return model, []


def fit_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: LogisticConfig,
    seed: int,
) -> tuple[Pipeline, list[str]]:
    """Fit standardized multinomial logistic regression strictly on training rows."""
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=config.C,
                    solver="lbfgs",
                    max_iter=config.max_iter,
                    random_state=seed,
                    class_weight=config.class_weight,
                ),
            ),
        ]
    )
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X_train, y_train)
        for w in caught:
            captured.append(f"{w.category.__name__}: {w.message}")
    return pipe, captured


def fit_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: BoostingConfig,
    *,
    balance: bool,
    seed: int,
) -> tuple[HistGradientBoostingClassifier, list[str]]:
    """Fit Histogram Gradient Boosting on unscaled features with optional train balancing."""
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        early_stopping=False,
        random_state=seed,
    )
    captured: list[str] = []
    sample_weight = compute_sample_weight("balanced", y_train) if balance else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_train, y_train, sample_weight=sample_weight)
        for w in caught:
            captured.append(f"{w.category.__name__}: {w.message}")
    return model, captured
