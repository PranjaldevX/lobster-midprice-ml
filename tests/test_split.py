"""Unit tests for purged chronological split boundaries, scaler isolation, and missing classes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from lob_ml.config import (
    BoostingConfig,
    DataConfig,
    ExperimentConfig,
    FeaturesConfig,
    LabelsConfig,
    LogisticConfig,
    MlpConfig,
    ModelsConfig,
    OutputConfig,
    SplitConfig,
)
from lob_ml.split import SplitError, chronological_split


def _cfg(h: int = 20) -> ExperimentConfig:
    return ExperimentConfig(
        seed=42,
        data=DataConfig("TEST", "2026-01-02", 10, Path("m.csv"), Path("b.csv"), synthetic=True),
        features=FeaturesConfig(),
        labels=LabelsConfig(horizon_events=h, threshold2_raw=0),
        split=SplitConfig(0.60, 0.20, 0.20),
        models=ModelsConfig(logistic=LogisticConfig(), boosting=BoostingConfig(), mlp=MlpConfig()),
        output=OutputConfig(),
    )


def _eligible_table(n: int = 1000, h: int = 20) -> pd.DataFrame:
    # Include all valid rows up to n - h - 1
    m = n - h
    idx = np.arange(m, dtype=np.int64)
    return pd.DataFrame(
        {
            "event_index": idx,
            "time_seconds": 34200.0 + idx * 0.1,
            "label_end_index": idx + h,
            "target": idx % 3,
            "f1": np.linspace(-1.0, 1.0, m),
            "f2": np.linspace(10.0, 20.0, m),
        }
    )


def test_chronological_purge_exact_n1000_h20() -> None:
    tbl = _eligible_table(n=1000, h=20)
    bundle = chronological_split(tbl, raw_n=1000, config=_cfg(h=20))

    # SRS §6.1: b1=600, b2=800 -> train max event=579 (end=599), valid 600..779 (end=799), test 800..979 (end=999)
    assert bundle.train["event_index"].max() == 579
    assert bundle.train["label_end_index"].max() == 599
    assert bundle.valid["event_index"].min() == 600
    assert bundle.valid["event_index"].max() == 779
    assert bundle.valid["label_end_index"].max() == 799
    assert bundle.test["event_index"].min() == 800
    assert bundle.test["event_index"].max() == 979
    assert bundle.audit["purged_rows"]["train_to_valid_boundary"] == 20
    assert bundle.audit["purged_rows"]["valid_to_test_boundary"] == 20
    assert bundle.audit["invariants"]["max_train_label_end_lt_min_valid_event"] is True
    assert bundle.audit["invariants"]["max_valid_label_end_lt_min_test_event"] is True


def test_scaler_fit_isolation_from_test_mutation() -> None:
    tbl1 = _eligible_table(n=1000, h=20)
    b1 = chronological_split(tbl1, raw_n=1000, config=_cfg(h=20))

    tbl2 = tbl1.copy()
    tbl2.loc[tbl2["event_index"] >= 800, ["f1", "f2"]] = 1e6
    b2 = chronological_split(tbl2, raw_n=1000, config=_cfg(h=20))

    s1 = StandardScaler().fit(b1.train[["f1", "f2"]].to_numpy())
    s2 = StandardScaler().fit(b2.train[["f1", "f2"]].to_numpy())

    assert np.allclose(s1.mean_, s2.mean_)
    assert np.allclose(s1.scale_, s2.scale_)
    assert np.allclose(s1.transform(b1.train[["f1", "f2"]].to_numpy()), s2.transform(b2.train[["f1", "f2"]].to_numpy()))


def test_missing_class_fails_with_actionable_diagnostic() -> None:
    tbl = _eligible_table(n=1000, h=20)
    # Remove class 2 from VALID
    tbl.loc[(tbl["event_index"] >= 600) & (tbl["event_index"] < 800) & (tbl["target"] == 2), "target"] = 1
    with pytest.raises(SplitError, match="missing classes \\['UP'\\]"):
        chronological_split(tbl, raw_n=1000, config=_cfg(h=20), require_all_classes=True)
