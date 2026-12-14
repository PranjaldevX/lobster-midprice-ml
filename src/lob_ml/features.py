"""Causal, vectorized limit order book and trade-flow feature engineering."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from lob_ml.config import ExperimentConfig
from lob_ml.data import DUMMY_ASK_PRICE, DUMMY_BID_PRICE

METADATA_COLUMNS = (
    "ticker",
    "date",
    "segment_id",
    "event_index",
    "time_seconds",
    "label_end_index",
    "target",
    "mid2_raw",
)


def get_feature_columns(feature_set: str, config: ExperimentConfig) -> list[str]:
    """Return the exact allowlisted, ordered feature column names for `feature_set`."""
    levels = list(config.features.imbalance_levels)
    imbalance_cols = [f"imbalance_{lvl}" for lvl in levels]
    if feature_set == "imbalance_only":
        return imbalance_cols
    if feature_set != "full":
        raise ValueError(f"Unknown feature_set {feature_set!r}; expected 'full' or 'imbalance_only'.")

    max_lvl = max(levels)
    depth_cols = ["log_depth_bid_1", "log_depth_ask_1"]
    if max_lvl != 1:
        depth_cols.extend([f"log_depth_bid_{max_lvl}", f"log_depth_ask_{max_lvl}"])

    return_cols = [f"return_{lag}_bps" for lag in config.features.return_lags]
    vol_col = f"volatility_{config.features.volatility_window}_bps"
    tw = config.features.trade_window
    trade_cols = [
        f"vwap_offset_bps_{tw}",
        f"has_trade_{tw}",
        f"trade_volume_log_{tw}",
        f"signed_trade_imbalance_{tw}",
    ]

    return (
        imbalance_cols
        + ["spread_bps"]
        + depth_cols
        + ["microprice_offset_bps"]
        + return_cols
        + [vol_col]
        + trade_cols
    )


def required_warmup_events(config: ExperimentConfig) -> int:
    """Minimum number of prior events in a continuous segment before a row is valid."""
    max_lag = max(config.features.return_lags)
    vol_req = config.features.volatility_window  # needs 1-event return + (W-1) more => seg_pos >= W
    trade_req = config.features.trade_window - 1
    return max(max_lag, vol_req, trade_req)


def _rolling_sum_within_segment(arr: np.ndarray, window: int) -> np.ndarray:
    """Exact O(N) causal trailing window sum over a single contiguous segment."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr, out=csum[1:])
    out[window - 1 :] = csum[window:] - csum[:-window]
    return out


def build_features(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """Compute strictly causal features separately inside each continuous `segment_id`."""
    n = len(df)
    levels = list(config.features.imbalance_levels)
    max_lvl = max(levels)
    lags = list(config.features.return_lags)
    vol_win = int(config.features.volatility_window)
    trade_win = int(config.features.trade_window)
    warmup = required_warmup_events(config)

    # Pre-allocate output feature arrays with NaN
    feature_names = get_feature_columns("full", config)
    arrays: dict[str, np.ndarray] = {name: np.full(n, np.nan, dtype=np.float64) for name in feature_names}
    has_valid_features = np.zeros(n, dtype=bool)

    # Extract raw arrays once
    seg_ids = df["segment_id"].to_numpy(dtype=np.int64)
    is_usable = df["is_usable"].to_numpy(dtype=bool)
    valid_exec = df["valid_exec"].to_numpy(dtype=bool)
    msg_price_usd = df["price_raw"].to_numpy(dtype=np.float64) / 10000.0
    msg_size = df["size"].to_numpy(dtype=np.float64)
    msg_dir = df["direction"].to_numpy(dtype=np.float64)

    ask_p1_raw = df["ask_price_1"].to_numpy(dtype=np.float64)
    bid_p1_raw = df["bid_price_1"].to_numpy(dtype=np.float64)
    ask_s1 = df["ask_size_1"].to_numpy(dtype=np.float64)
    bid_s1 = df["bid_size_1"].to_numpy(dtype=np.float64)
    mid2_raw = ask_p1_raw + bid_p1_raw  # 2 * 10,000 * mid_usd

    # Valid book depth sums B_k, A_k ignoring dummy levels
    depth_bid: dict[int, np.ndarray] = {}
    depth_ask: dict[int, np.ndarray] = {}
    cum_bid = np.zeros(n, dtype=np.float64)
    cum_ask = np.zeros(n, dtype=np.float64)
    needed_levels: Iterable[int] = range(1, max(config.data.depth, max_lvl) + 1)
    for lvl in needed_levels:
        if lvl > max_lvl and lvl != 1:
            continue
        ap = df[f"ask_price_{lvl}"].to_numpy(dtype=np.int64)
        bp = df[f"bid_price_{lvl}"].to_numpy(dtype=np.int64)
        asz = df[f"ask_size_{lvl}"].to_numpy(dtype=np.float64)
        bsz = df[f"bid_size_{lvl}"].to_numpy(dtype=np.float64)

        valid_a = (ap < DUMMY_ASK_PRICE) & (ap > 0) & (asz > 0)
        valid_b = (bp > DUMMY_BID_PRICE) & (bp > 0) & (bsz > 0)
        cum_ask = cum_ask + np.where(valid_a, asz, 0.0)
        cum_bid = cum_bid + np.where(valid_b, bsz, 0.0)

        if lvl in levels or lvl in (1, max_lvl):
            depth_bid[lvl] = cum_bid.copy()
            depth_ask[lvl] = cum_ask.copy()

    # Execution contributions (only valid types 4 and 5)
    exec_vol = np.where(valid_exec, msg_size, 0.0)
    exec_notional = np.where(valid_exec, msg_price_usd * msg_size, 0.0)
    # Aggressor sign is opposite the resting side direction (+1 resting buy -> -1 sell aggressor)
    exec_signed_vol = np.where(valid_exec, (-msg_dir) * msg_size, 0.0)

    # Process each contiguous usable segment independently to forbid cross-segment leakage
    unique_segs = np.unique(seg_ids[is_usable & (seg_ids >= 0)])
    for seg in unique_segs:
        mask = seg_ids == seg
        idx = np.flatnonzero(mask)
        m = len(idx)
        if m == 0:
            continue

        # Assert contiguity inside segment
        if m > 1 and not np.all(np.diff(idx) == 1):
            raise RuntimeError(f"Non-contiguous segment_id={seg} encountered.")

        s = slice(int(idx[0]), int(idx[-1]) + 1)
        a1 = ask_p1_raw[s] / 10000.0
        b1 = bid_p1_raw[s] / 10000.0
        mid_usd = 0.5 * (a1 + b1)
        spread_usd = a1 - b1
        m2 = mid2_raw[s]

        # 1. Imbalances
        for lvl in levels:
            b_k = depth_bid[lvl][s]
            a_k = depth_ask[lvl][s]
            denom = b_k + a_k
            imb = np.full(m, np.nan, dtype=np.float64)
            pos = denom > 0.0
            imb[pos] = (b_k[pos] - a_k[pos]) / denom[pos]
            arrays[f"imbalance_{lvl}"][s] = imb

        # 2. Spread & log depths
        arrays["spread_bps"][s] = np.where(mid_usd > 0.0, 10000.0 * spread_usd / mid_usd, np.nan)
        arrays["log_depth_bid_1"][s] = np.log1p(depth_bid[1][s])
        arrays["log_depth_ask_1"][s] = np.log1p(depth_ask[1][s])
        if max_lvl != 1:
            arrays[f"log_depth_bid_{max_lvl}"][s] = np.log1p(depth_bid[max_lvl][s])
            arrays[f"log_depth_ask_{max_lvl}"][s] = np.log1p(depth_ask[max_lvl][s])

        # 3. Microprice offset (bps)
        bs1_seg = bid_s1[s]
        as1_seg = ask_s1[s]
        top_denom = bs1_seg + as1_seg
        micro_off = np.full(m, np.nan, dtype=np.float64)
        valid_top = (top_denom > 0.0) & (mid_usd > 0.0)
        microprice = (a1[valid_top] * bs1_seg[valid_top] + b1[valid_top] * as1_seg[valid_top]) / top_denom[valid_top]
        micro_off[valid_top] = 10000.0 * (microprice - mid_usd[valid_top]) / mid_usd[valid_top]
        arrays["microprice_offset_bps"][s] = micro_off

        # 4. Trailing lagged returns (bps)
        ret1 = np.full(m, np.nan, dtype=np.float64)
        if m > 1:
            ret1[1:] = 10000.0 * (m2[1:] / m2[:-1] - 1.0)
        for lag in lags:
            if lag == 1:
                arrays["return_1_bps"][s] = ret1
            else:
                ret_l = np.full(m, np.nan, dtype=np.float64)
                if m > lag:
                    ret_l[lag:] = 10000.0 * (m2[lag:] / m2[:-lag] - 1.0)
                arrays[f"return_{lag}_bps"][s] = ret_l

        # 5. Trailing volatility of 1-event returns (sample std ddof=1, requiring vol_win valid returns)
        vol_series = pd.Series(ret1).rolling(window=vol_win, min_periods=vol_win).std(ddof=1).to_numpy(dtype=np.float64)
        arrays[f"volatility_{vol_win}_bps"][s] = vol_series

        # 6. Trailing execution VWAP & trade-flow features
        roll_vol = _rolling_sum_within_segment(exec_vol[s], trade_win)
        roll_notional = _rolling_sum_within_segment(exec_notional[s], trade_win)
        roll_signed = _rolling_sum_within_segment(exec_signed_vol[s], trade_win)

        complete_win = np.isfinite(roll_vol)
        has_trade = np.where(complete_win, np.where(roll_vol > 0.0, 1.0, 0.0), np.nan)
        trade_vol_log = np.where(complete_win, np.log1p(np.maximum(roll_vol, 0.0)), np.nan)

        vwap_off = np.full(m, np.nan, dtype=np.float64)
        signed_imb = np.full(m, np.nan, dtype=np.float64)

        no_trade_mask = complete_win & (roll_vol == 0.0)
        vwap_off[no_trade_mask] = 0.0
        signed_imb[no_trade_mask] = 0.0

        pos_trade_mask = complete_win & (roll_vol > 0.0) & (mid_usd > 0.0)
        vwap_vals = roll_notional[pos_trade_mask] / roll_vol[pos_trade_mask]
        vwap_off[pos_trade_mask] = 10000.0 * (vwap_vals - mid_usd[pos_trade_mask]) / mid_usd[pos_trade_mask]
        signed_imb[pos_trade_mask] = roll_signed[pos_trade_mask] / roll_vol[pos_trade_mask]

        arrays[f"vwap_offset_bps_{trade_win}"][s] = vwap_off
        arrays[f"has_trade_{trade_win}"][s] = has_trade
        arrays[f"trade_volume_log_{trade_win}"][s] = trade_vol_log
        arrays[f"signed_trade_imbalance_{trade_win}"][s] = signed_imb

        # Enforce consistent warm-up drop and finiteness across all features
        seg_valid = np.ones(m, dtype=bool)
        if m <= warmup:
            seg_valid[:] = False
        else:
            seg_valid[:warmup] = False
        for fname in feature_names:
            seg_valid &= np.isfinite(arrays[fname][s])
        has_valid_features[s] = seg_valid

    out_df = pd.DataFrame(
        {
            "event_index": df["event_index"].to_numpy(dtype=np.int64),
            "time_seconds": df["time_seconds"].to_numpy(dtype=np.float64),
            "segment_id": seg_ids,
            "has_valid_features": has_valid_features,
        }
    )
    for fname in feature_names:
        out_df[fname] = arrays[fname]
    return out_df
