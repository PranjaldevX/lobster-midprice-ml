"""Unit tests for causal feature calculations, VWAP, aggressor sign, warm-up, and leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
from lob_ml.data import DUMMY_ASK_PRICE, DUMMY_BID_PRICE, orderbook_columns, validate_and_segment
from lob_ml.features import build_features, get_feature_columns


def _make_cfg(depth: int = 2, trade_window: int = 4, vol_window: int = 3, lags: list[int] | None = None) -> ExperimentConfig:
    return ExperimentConfig(
        seed=42,
        data=DataConfig(
            ticker="TEST",
            date="2026-01-02",
            depth=depth,
            message_path=Path("m.csv"),
            orderbook_path=Path("b.csv"),
            synthetic=True,
        ),
        features=FeaturesConfig(
            imbalance_levels=[1, depth] if depth > 1 else [1],
            return_lags=lags or [1, 2],
            volatility_window=vol_window,
            trade_window=trade_window,
            sets=["full", "imbalance_only"],
        ),
        labels=LabelsConfig(horizon_events=2, threshold2_raw=0),
        split=SplitConfig(),
        models=ModelsConfig(logistic=LogisticConfig(), boosting=BoostingConfig(), mlp=MlpConfig()),
        output=OutputConfig(),
    )


def _synthetic_df(n: int, depth: int = 2) -> pd.DataFrame:
    rows: list[dict[str, int | float]] = []
    for i in range(n):
        row: dict[str, int | float] = {
            "event_index": i,
            "time_seconds": 34200.0 + 0.1 * i,
            "event_type": 1,
            "order_id": 1000 + i,
            "size": 100,
            "price_raw": 1_000_000,
            "direction": 1,
            "ask_price_1": 1_000_200,
            "ask_size_1": 100,
            "bid_price_1": 1_000_000,
            "bid_size_1": 300,
        }
        if depth >= 2:
            row.update(
                {
                    "ask_price_2": 1_000_400,
                    "ask_size_2": 200,
                    "bid_price_2": 999_800,
                    "bid_size_2": 200,
                }
            )
        rows.append(row)
    cols = ["event_index", "time_seconds", "event_type", "order_id", "size", "price_raw", "direction"] + orderbook_columns(depth)
    return pd.DataFrame(rows)[cols]


def test_hand_calculated_srs_example_and_dummy_levels() -> None:
    df = _synthetic_df(10, depth=2)
    # Set dummy level 2 on row 5 -> should not contaminate imbalance_2 or depth
    df.loc[5, "ask_price_2"] = DUMMY_ASK_PRICE
    df.loc[5, "ask_size_2"] = 0
    df.loc[5, "bid_price_2"] = DUMMY_BID_PRICE
    df.loc[5, "bid_size_2"] = 0

    seg_df, _ = validate_and_segment(df, depth=2)
    cfg = _make_cfg(depth=2, trade_window=4, vol_window=3, lags=[1, 2])
    feat = build_features(seg_df, cfg)

    # Row 5 is after warmup (max(2, 3, 3) = 3)
    row = feat.loc[5]
    # bid=$100.00 (300), ask=$100.02 (100) -> mid=$100.01, spread=$0.02, imb1=0.5
    assert row["imbalance_1"] == pytest.approx(0.5)
    assert row["imbalance_2"] == pytest.approx(0.5)  # dummy level 2 contributed 0
    assert row["spread_bps"] == pytest.approx(10000.0 * 0.02 / 100.01)
    # microprice = (100.02*300 + 100.00*100)/400 = 100.015 -> offset = +0.005 / 100.01 * 10000
    expected_micro_bps = 10000.0 * (100.015 - 100.01) / 100.01
    assert row["microprice_offset_bps"] == pytest.approx(expected_micro_bps)
    assert row["has_trade_4"] == 0.0
    assert row["vwap_offset_bps_4"] == 0.0
    assert row["signed_trade_imbalance_4"] == 0.0


def test_vwap_aggressor_sign_and_warmup() -> None:
    df = _synthetic_df(8, depth=2)
    # Trailing window=4 at row 6 covers indices [3, 4, 5, 6]
    # Row 3: visible execution of resting sell (dir=-1) -> aggressor BUY (+1), 100 @ $100.00
    df.loc[3, ["event_type", "size", "price_raw", "direction"]] = [4, 100, 1_000_000, -1]
    # Row 4: hidden execution of resting sell (dir=-1) -> aggressor BUY (+1), 300 @ $102.00
    df.loc[4, ["event_type", "size", "price_raw", "direction"]] = [5, 300, 1_020_000, -1]
    # Row 5: cross/auction trade (type 6) -> MUST be excluded from VWAP & volume
    df.loc[5, ["event_type", "size", "price_raw", "direction"]] = [6, 500, 1_050_000, 1]
    # Row 6: limit order submission (type 1) -> MUST be excluded from VWAP
    df.loc[6, ["event_type", "size", "price_raw", "direction"]] = [1, 900, 990_000, 1]

    seg_df, _ = validate_and_segment(df, depth=2)
    cfg = _make_cfg(depth=2, trade_window=4, vol_window=3, lags=[1, 2])
    feat = build_features(seg_df, cfg)

    # Warmup=3 -> indices 0,1,2 invalid; >=3 valid
    assert feat["has_valid_features"].tolist()[:3] == [False, False, False]
    assert feat.loc[6, "has_valid_features"]

    # VWAP = (100*100 + 300*102) / 400 = 101.50; mid = 100.01
    expected_vwap_bps = 10000.0 * (101.50 - 100.01) / 100.01
    assert feat.loc[6, "vwap_offset_bps_4"] == pytest.approx(expected_vwap_bps)
    assert feat.loc[6, "has_trade_4"] == 1.0
    assert feat.loc[6, "trade_volume_log_4"] == pytest.approx(np.log1p(400.0))
    assert feat.loc[6, "signed_trade_imbalance_4"] == pytest.approx(1.0)


def test_future_mutation_invariance() -> None:
    df1 = _synthetic_df(15, depth=2)
    # Introduce quote changes and executions before index 8
    df1.loc[5, "bid_size_1"] = 500
    df1.loc[6, ["event_type", "size", "price_raw", "direction"]] = [4, 200, 1_000_200, -1]
    df1.loc[7, ["ask_price_1", "bid_price_1"]] = [1_000_300, 1_000_100]

    df2 = df1.copy()
    # Mutate strictly future rows (>= 9)
    df2.loc[9:, "ask_price_1"] = 1_050_000
    df2.loc[9:, "bid_price_1"] = 1_040_000
    df2.loc[9:, "bid_size_1"] = 9999
    df2.loc[10, ["event_type", "size", "price_raw", "direction"]] = [4, 5000, 1_045_000, 1]

    cfg = _make_cfg(depth=2, trade_window=4, vol_window=3, lags=[1, 2])
    cols = get_feature_columns("full", cfg)

    seg1, _ = validate_and_segment(df1, depth=2)
    seg2, _ = validate_and_segment(df2, depth=2)
    f1 = build_features(seg1, cfg)
    f2 = build_features(seg2, cfg)

    # All features at event_index <= 8 must be bit-identical
    sub1 = f1.loc[:8, cols].to_numpy()
    sub2 = f2.loc[:8, cols].to_numpy()
    assert np.array_equal(sub1, sub2, equal_nan=True)
