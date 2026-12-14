"""Exact fixed-point event-horizon label generation within continuous segments."""

from __future__ import annotations

import numpy as np
import pandas as pd


CLASS_NAMES = ("DOWN", "FLAT", "UP")
CLASS_TO_ID = {"DOWN": 0, "FLAT": 1, "UP": 2}
ID_TO_CLASS = {0: "DOWN", 1: "FLAT", 2: "UP"}


def build_labels(
    df: pd.DataFrame,
    horizon_events: int,
    threshold2_raw: int = 0,
) -> pd.DataFrame:
    """Compute exact int64 mid-price direction targets H events ahead within each segment.

    Expects `df` from `validate_and_segment`, containing `event_index`, `segment_id`,
    `is_usable`, `ask_price_1`, and `bid_price_1`.
    Never shifts across segment boundaries or non-contiguous indices; tail H rows of
    each segment receive NaN targets and are excluded by downstream filtering.
    """
    if horizon_events < 1:
        raise ValueError(f"horizon_events must be >= 1, got {horizon_events}.")
    if threshold2_raw < 0:
        raise ValueError(f"threshold2_raw must be >= 0, got {threshold2_raw}.")

    n = len(df)
    event_index = df["event_index"].to_numpy(dtype=np.int64)
    segment_id = df["segment_id"].to_numpy(dtype=np.int64)
    is_usable = df["is_usable"].to_numpy(dtype=bool)
    ask_p1 = df["ask_price_1"].to_numpy(dtype=np.int64)
    bid_p1 = df["bid_price_1"].to_numpy(dtype=np.int64)

    # Exact integer sum: 2 * 10,000 * mid_price_usd
    mid2_raw = ask_p1 + bid_p1

    has_valid_label = np.zeros(n, dtype=bool)
    target = np.full(n, -1, dtype=np.int64)
    label_end_index = np.full(n, -1, dtype=np.int64)

    h = int(horizon_events)
    if n > h:
        valid_pair = (
            is_usable[:-h]
            & is_usable[h:]
            & (segment_id[:-h] >= 0)
            & (segment_id[:-h] == segment_id[h:])
            & (event_index[h:] == event_index[:-h] + h)
        )
        delta2 = mid2_raw[h:] - mid2_raw[:-h]
        pair_target = np.ones(n - h, dtype=np.int64)  # default FLAT (1)
        pair_target[delta2 < -threshold2_raw] = 0     # DOWN (0)
        pair_target[delta2 > threshold2_raw] = 2      # UP (2)

        has_valid_label[:-h] = valid_pair
        target[:-h] = np.where(valid_pair, pair_target, -1)
        label_end_index[:-h] = np.where(valid_pair, event_index[h:], -1)

    return pd.DataFrame(
        {
            "event_index": event_index,
            "mid2_raw": mid2_raw,
            "target": target,
            "label_end_index": label_end_index,
            "has_valid_label": has_valid_label,
        }
    )
