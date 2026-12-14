"""Unit tests for integer-safe horizon labels, deadband boundaries, tails, and segment breaks."""

from __future__ import annotations

import pandas as pd

from lob_ml.labels import build_labels


def _base_seg_df(mid_bids: list[int], spreads: int = 200, usable: list[bool] | None = None, segs: list[int] | None = None) -> pd.DataFrame:
    n = len(mid_bids)
    return pd.DataFrame(
        {
            "event_index": list(range(n)),
            "bid_price_1": mid_bids,
            "ask_price_1": [b + spreads for b in mid_bids],
            "is_usable": usable if usable is not None else [True] * n,
            "segment_id": segs if segs is not None else [0] * n,
        }
    )


def test_up_flat_down_and_exact_deadband_boundaries() -> None:
    # mid2_raw = 2*bid + 200; H = 2
    # row 0 -> 2: +200 -> UP with threshold 199, FLAT with threshold 200
    # row 1 -> 3: -200 -> DOWN with threshold 199, FLAT with threshold 200
    # row 2 -> 4: 0 -> FLAT
    bids = [1_000_000, 1_000_000, 1_000_100, 999_900, 1_000_100]
    df = _base_seg_df(bids)

    lbl_0 = build_labels(df, horizon_events=2, threshold2_raw=0)
    assert lbl_0["has_valid_label"].tolist() == [True, True, True, False, False]
    assert lbl_0.loc[0, "target"] == 2  # UP
    assert lbl_0.loc[1, "target"] == 0  # DOWN
    assert lbl_0.loc[2, "target"] == 1  # FLAT
    assert lbl_0.loc[0, "label_end_index"] == 2

    lbl_199 = build_labels(df, horizon_events=2, threshold2_raw=199)
    assert lbl_199.loc[0, "target"] == 2
    assert lbl_199.loc[1, "target"] == 0

    lbl_200 = build_labels(df, horizon_events=2, threshold2_raw=200)
    assert lbl_200.loc[0, "target"] == 1  # exact deadband boundary -> FLAT
    assert lbl_200.loc[1, "target"] == 1


def test_large_int64_prices_and_segment_boundary_exclusion() -> None:
    base = 6_000_000_000  # > int32
    bids = [base, base, base + 100, base + 200, base + 300, base + 400]
    # Halt/gap at index 2 splits segment 0 (rows 0..1) and segment 1 (rows 3..5)
    usable = [True, True, False, True, True, True]
    segs = [0, 0, -1, 1, 1, 1]
    df = _base_seg_df(bids, usable=usable, segs=segs)

    lbl = build_labels(df, horizon_events=2, threshold2_raw=0)
    # Segment 0 only has 2 rows (0, 1) -> neither can reach +2 within seg 0
    # Segment 1 has rows 3, 4, 5 -> only row 3 reaches row 5; rows 4, 5 are tail H=2 excluded
    assert lbl["has_valid_label"].tolist() == [False, False, False, True, False, False]
    assert lbl.loc[3, "target"] == 2
    assert lbl.loc[3, "label_end_index"] == 5
