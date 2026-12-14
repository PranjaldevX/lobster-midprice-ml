"""LOBSTER ingestion, alignment checks, halt state machine, and quality auditing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DUMMY_ASK_PRICE = 9999999999
DUMMY_BID_PRICE = -9999999999
ALLOWED_EVENT_TYPES = (1, 2, 3, 4, 5, 6, 7)

MESSAGE_COLUMNS = [
    "time_seconds",
    "event_type",
    "order_id",
    "size",
    "price_raw",
    "direction",
]


class DataValidationError(ValueError):
    """Raised when LOBSTER files fail schema, alignment, or integrity checks."""


def orderbook_columns(depth: int) -> list[str]:
    """Return ordered LOBSTER orderbook column names for `depth` levels."""
    cols: list[str] = []
    for level in range(1, depth + 1):
        cols.extend(
            [
                f"ask_price_{level}",
                f"ask_size_{level}",
                f"bid_price_{level}",
                f"bid_size_{level}",
            ]
        )
    return cols


def _verify_csv_shape(path: Path, expected_cols: int, label: str) -> int:
    """Verify file existence, non-emptiness, and exact column count per line."""
    if not path.exists():
        raise DataValidationError(f"{label} file not found: {path}")
    if not path.is_file():
        raise DataValidationError(f"{label} path is not a regular file: {path}")

    row_count = 0
    with path.open("r", encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle):
            stripped = raw_line.strip()
            if not stripped:
                raise DataValidationError(
                    f"{label} file {path} contains a blank line at row index {idx}."
                )
            col_count = len(stripped.split(","))
            if col_count != expected_cols:
                raise DataValidationError(
                    f"{label} file {path} row index {idx} has {col_count} columns, "
                    f"expected {expected_cols}."
                )
            row_count += 1

    if row_count == 0:
        raise DataValidationError(f"{label} file {path} is empty.")
    return row_count


def load_lobster(
    message_path: Path | str,
    orderbook_path: Path | str,
    depth: int,
) -> pd.DataFrame:
    """Load paired LOBSTER message and orderbook CSV files with strict alignment checks."""
    if depth < 1:
        raise DataValidationError(f"depth must be >= 1, got {depth}.")

    msg_path = Path(message_path)
    book_path = Path(orderbook_path)

    msg_rows = _verify_csv_shape(msg_path, len(MESSAGE_COLUMNS), "message")
    book_cols = orderbook_columns(depth)
    book_rows = _verify_csv_shape(book_path, len(book_cols), "orderbook")

    if msg_rows != book_rows:
        raise DataValidationError(
            f"Row count mismatch: {msg_path} has {msg_rows} rows, "
            f"while {book_path} has {book_rows} rows."
        )

    msg_dtypes: dict[str, Any] = {
        "time_seconds": "float64",
        "event_type": "int64",
        "order_id": "int64",
        "size": "int64",
        "price_raw": "int64",
        "direction": "int64",
    }
    book_dtypes: dict[str, Any] = {col: "int64" for col in book_cols}

    try:
        msg_df = pd.read_csv(
            msg_path,
            header=None,
            names=MESSAGE_COLUMNS,
            dtype=msg_dtypes,
        )
    except Exception as exc:
        raise DataValidationError(f"Failed parsing message file {msg_path}: {exc}") from exc

    try:
        book_df = pd.read_csv(
            book_path,
            header=None,
            names=book_cols,
            dtype=book_dtypes,
        )
    except Exception as exc:
        raise DataValidationError(f"Failed parsing orderbook file {book_path}: {exc}") from exc

    if len(msg_df) != len(book_df):
        raise DataValidationError(
            f"Parsed row count mismatch: message={len(msg_df)}, orderbook={len(book_df)}."
        )

    combined = pd.concat([msg_df.reset_index(drop=True), book_df.reset_index(drop=True)], axis=1)
    combined.insert(0, "event_index", np.arange(len(combined), dtype=np.int64))

    # Fail-fast numeric and domain integrity checks
    if combined.isna().any().any():
        bad_cols = combined.columns[combined.isna().any()].tolist()
        raise DataValidationError(f"Malformed or missing numeric values in columns: {bad_cols}")

    times = combined["time_seconds"].to_numpy(dtype=np.float64)
    if not np.isfinite(times).all():
        bad_idx = int(np.flatnonzero(~np.isfinite(times))[0])
        raise DataValidationError(f"Non-finite time_seconds at event_index {bad_idx}.")

    if len(times) > 1:
        neg_dt = np.flatnonzero(np.diff(times) < 0.0)
        if len(neg_dt) > 0:
            idx = int(neg_dt[0]) + 1
            raise DataValidationError(
                f"Decreasing timestamp at event_index {idx}: "
                f"{times[idx]} < {times[idx - 1]}."
            )

    event_types = combined["event_type"].to_numpy(dtype=np.int64)
    invalid_et = np.flatnonzero(~np.isin(event_types, ALLOWED_EVENT_TYPES))
    if len(invalid_et) > 0:
        idx = int(invalid_et[0])
        raise DataValidationError(
            f"Unsupported event_type {int(event_types[idx])} at event_index {idx}."
        )

    msg_sizes = combined["size"].to_numpy(dtype=np.int64)
    neg_msg_size = np.flatnonzero(msg_sizes < 0)
    if len(neg_msg_size) > 0:
        idx = int(neg_msg_size[0])
        raise DataValidationError(
            f"Negative message size {int(msg_sizes[idx])} at event_index {idx}."
        )

    for lvl in range(1, depth + 1):
        for side_col in (f"ask_size_{lvl}", f"bid_size_{lvl}"):
            vals = combined[side_col].to_numpy(dtype=np.int64)
            neg_idx = np.flatnonzero(vals < 0)
            if len(neg_idx) > 0:
                idx = int(neg_idx[0])
                raise DataValidationError(
                    f"Negative book size in {side_col}={int(vals[idx])} at event_index {idx}."
                )

    return combined


def _compute_halt_mask(event_types: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """Compute per-row halted boolean mask from type-7 status events."""
    n = len(event_types)
    is_halted = np.zeros(n, dtype=bool)
    status_indices = np.flatnonzero(event_types == 7)
    halted_now = False
    cursor = 0

    for idx in status_indices:
        idx_int = int(idx)
        if halted_now and idx_int > cursor:
            is_halted[cursor:idx_int] = True

        status_code = int(prices[idx_int])
        if status_code == -1:
            halted_now = True
            is_halted[idx_int] = True
            cursor = idx_int + 1
        elif status_code == 0:
            # Quoting-only / halt continuation does not resume trading
            halted_now = True
            is_halted[idx_int] = True
            cursor = idx_int + 1
        elif status_code == 1:
            # Trading resumes after the status message row itself
            is_halted[idx_int] = True
            halted_now = False
            cursor = idx_int + 1
        else:
            raise DataValidationError(
                f"Unexpected status price_raw={status_code} for event_type=7 at event_index {idx_int}. "
                "Expected -1 (halt), 0 (quoting-only), or 1 (resume)."
            )

    if halted_now and cursor < n:
        is_halted[cursor:n] = True
    return is_halted


def validate_and_segment(df: pd.DataFrame, depth: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate quotes/halts, assign contiguous `segment_id`s, and emit data_quality report."""
    out = df.copy()
    n = len(out)
    event_types = out["event_type"].to_numpy(dtype=np.int64)
    prices = out["price_raw"].to_numpy(dtype=np.int64)
    sizes = out["size"].to_numpy(dtype=np.int64)
    directions = out["direction"].to_numpy(dtype=np.int64)
    times = out["time_seconds"].to_numpy(dtype=np.float64)

    is_status = event_types == 7
    is_halted = _compute_halt_mask(event_types, prices)

    ask_p1 = out["ask_price_1"].to_numpy(dtype=np.int64)
    bid_p1 = out["bid_price_1"].to_numpy(dtype=np.int64)
    ask_s1 = out["ask_size_1"].to_numpy(dtype=np.int64)
    bid_s1 = out["bid_size_1"].to_numpy(dtype=np.int64)

    tob_present = (
        (bid_p1 > 0)
        & (ask_p1 > 0)
        & (bid_p1 > DUMMY_BID_PRICE)
        & (ask_p1 < DUMMY_ASK_PRICE)
        & (bid_s1 > 0)
        & (ask_s1 > 0)
    )
    crossed_or_locked = tob_present & (ask_p1 <= bid_p1)
    invalid_tob = ~tob_present

    # Deeper book ordering checks & dummy counts
    invalid_book_order = np.zeros(n, dtype=bool)
    dummy_level_counts: dict[str, dict[str, int]] = {}

    prev_bid_p = bid_p1
    prev_ask_p = ask_p1
    prev_bid_active = tob_present
    prev_ask_active = tob_present

    dummy_level_counts["level_1"] = {
        "ask_dummy": int((ask_p1 >= DUMMY_ASK_PRICE).sum()),
        "bid_dummy": int((bid_p1 <= DUMMY_BID_PRICE).sum()),
    }

    for lvl in range(2, depth + 1):
        ask_p = out[f"ask_price_{lvl}"].to_numpy(dtype=np.int64)
        bid_p = out[f"bid_price_{lvl}"].to_numpy(dtype=np.int64)
        ask_s = out[f"ask_size_{lvl}"].to_numpy(dtype=np.int64)
        bid_s = out[f"bid_size_{lvl}"].to_numpy(dtype=np.int64)

        ask_dummy = ask_p >= DUMMY_ASK_PRICE
        bid_dummy = bid_p <= DUMMY_BID_PRICE
        dummy_level_counts[f"level_{lvl}"] = {
            "ask_dummy": int(ask_dummy.sum()),
            "bid_dummy": int(bid_dummy.sum()),
        }

        ask_active = (~ask_dummy) & (ask_s > 0)
        bid_active = (~bid_dummy) & (bid_s > 0)

        bad_ask = ask_active & ((~prev_ask_active) | (ask_p <= prev_ask_p) | (ask_p <= 0))
        bad_bid = bid_active & ((~prev_bid_active) | (bid_p >= prev_bid_p) | (bid_p <= 0))
        invalid_book_order |= bad_ask | bad_bid

        prev_ask_p = ask_p
        prev_bid_p = bid_p
        prev_ask_active = ask_active
        prev_bid_active = bid_active

    is_usable = (~is_status) & (~is_halted) & tob_present & (~crossed_or_locked) & (~invalid_book_order)

    # Assign contiguous segment IDs; -1 marks unusable rows
    segment_id = np.full(n, -1, dtype=np.int64)
    segments_summary: list[dict[str, int | float]] = []
    if n > 0:
        starts = np.flatnonzero(is_usable & np.concatenate(([True], ~is_usable[:-1])))
        ends = np.flatnonzero(is_usable & np.concatenate((~is_usable[1:], [True])))
        for seg_idx, (s_idx, e_idx) in enumerate(zip(starts, ends)):
            s_i = int(s_idx)
            e_i = int(e_idx)
            segment_id[s_i : e_i + 1] = seg_idx
            segments_summary.append(
                {
                    "segment_id": seg_idx,
                    "start_event_index": s_i,
                    "end_event_index": e_i,
                    "row_count": e_i - s_i + 1,
                    "start_time_seconds": float(times[s_i]),
                    "end_time_seconds": float(times[e_i]),
                }
            )

    # Audit execution records (types 4 & 5)
    is_exec = np.isin(event_types, (4, 5))
    valid_exec = is_exec & (prices > 0) & (sizes > 0) & np.isin(directions, (-1, 1))
    invalid_exec = is_exec & (~valid_exec)

    out["is_usable"] = is_usable
    out["segment_id"] = segment_id
    out["valid_exec"] = valid_exec

    event_type_counts = {
        str(code): int((event_types == code).sum()) for code in ALLOWED_EVENT_TYPES
    }
    duplicate_timestamps = int((np.diff(times) == 0.0).sum()) if n > 1 else 0

    quality_report: dict[str, Any] = {
        "raw_rows": n,
        "usable_rows": int(is_usable.sum()),
        "excluded_rows": int((~is_usable).sum()),
        "session_start_seconds": float(times[0]),
        "session_end_seconds": float(times[-1]),
        "duplicate_timestamp_rows": duplicate_timestamps,
        "event_type_counts": event_type_counts,
        "invalid_counts_by_reason": {
            "status_row_type_7": int(is_status.sum()),
            "halted_non_status": int((is_halted & (~is_status)).sum()),
            "invalid_top_of_book": int((~is_status & ~is_halted & invalid_tob).sum()),
            "crossed_or_locked_tob": int((~is_status & ~is_halted & crossed_or_locked).sum()),
            "invalid_book_order": int(
                (~is_status & ~is_halted & tob_present & ~crossed_or_locked & invalid_book_order).sum()
            ),
            "invalid_execution_records": int(invalid_exec.sum()),
        },
        "dummy_level_counts": dummy_level_counts,
        "segment_count": len(segments_summary),
        "segments": segments_summary,
    }

    if quality_report["usable_rows"] == 0:
        raise DataValidationError(
            "Validation produced 0 usable order book rows. Inspect invalid_counts_by_reason."
        )

    return out, quality_report
