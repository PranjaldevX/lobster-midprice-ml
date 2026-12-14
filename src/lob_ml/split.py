"""Purged chronological train/validation/test partitioning and leakage auditing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lob_ml.config import ExperimentConfig
from lob_ml.labels import CLASS_NAMES


class SplitError(ValueError):
    """Raised when chronological partitioning or class support invariants fail."""


@dataclass
class SplitBundle:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    audit: dict[str, Any]


def _class_counts(targets: np.ndarray) -> dict[str, int]:
    return {name: int((targets == idx).sum()) for idx, name in enumerate(CLASS_NAMES)}


def _missing_classes(counts: dict[str, int]) -> list[str]:
    return [name for name, count in counts.items() if count == 0]


def chronological_split(
    table: pd.DataFrame,
    raw_n: int,
    config: ExperimentConfig,
    *,
    require_all_classes: bool = True,
) -> SplitBundle:
    """Split eligible feature+label rows into purged chronological TRAIN/VALID/TEST sets.

    Boundary formulas (raw event index space 0..raw_n-1):
      b1 = floor(train_fraction * raw_n)
      b2 = floor((train_fraction + validation_fraction) * raw_n)
      TRAIN: event_index < b1  AND label_end_index < b1
      VALID: b1 <= event_index < b2 AND label_end_index < b2
      TEST:  b2 <= event_index < raw_n AND label_end_index < raw_n
    """
    if raw_n <= 0:
        raise SplitError(f"raw_n must be positive, got {raw_n}.")
    if table.empty:
        raise SplitError("Cannot split an empty feature/label table.")

    b1 = int(math.floor(config.split.train_fraction * raw_n))
    b2 = int(math.floor((config.split.train_fraction + config.split.validation_fraction) * raw_n))

    idx = table["event_index"].to_numpy(dtype=np.int64)
    end_idx = table["label_end_index"].to_numpy(dtype=np.int64)

    train_mask = (idx < b1) & (end_idx < b1)
    valid_mask = (idx >= b1) & (idx < b2) & (end_idx < b2)
    test_mask = (idx >= b2) & (idx < raw_n) & (end_idx < raw_n)

    purged_train_boundary = int(((idx < b1) & (end_idx >= b1)).sum())
    purged_valid_boundary = int(((idx >= b1) & (idx < b2) & (end_idx >= b2)).sum())
    purged_test_boundary = int(((idx >= b2) & (end_idx >= raw_n)).sum())

    train_df = table.loc[train_mask].reset_index(drop=True)
    valid_df = table.loc[valid_mask].reset_index(drop=True)
    test_df = table.loc[test_mask].reset_index(drop=True)

    for split_name, part in (("train", train_df), ("valid", valid_df), ("test", test_df)):
        if part.empty:
            raise SplitError(
                f"Partition '{split_name}' has 0 eligible rows after warm-up and label purging "
                f"(raw_n={raw_n}, b1={b1}, b2={b2})."
            )

    # Strict leakage and disjointness assertions
    train_ids = set(train_df["event_index"].tolist())
    valid_ids = set(valid_df["event_index"].tolist())
    test_ids = set(test_df["event_index"].tolist())
    if (train_ids & valid_ids) or (valid_ids & test_ids) or (train_ids & test_ids):
        raise SplitError("Disjointness violation: partitions share event_index identifiers.")

    max_train_end = int(train_df["label_end_index"].max())
    min_valid_idx = int(valid_df["event_index"].min())
    max_valid_end = int(valid_df["label_end_index"].max())
    min_test_idx = int(test_df["event_index"].min())

    if max_train_end >= min_valid_idx:
        raise SplitError(
            f"Leakage violation: max(train.label_end_index)={max_train_end} >= "
            f"min(valid.event_index)={min_valid_idx}."
        )
    if max_valid_end >= min_test_idx:
        raise SplitError(
            f"Leakage violation: max(valid.label_end_index)={max_valid_end} >= "
            f"min(test.event_index)={min_test_idx}."
        )

    train_counts = _class_counts(train_df["target"].to_numpy(dtype=np.int64))
    valid_counts = _class_counts(valid_df["target"].to_numpy(dtype=np.int64))
    test_counts = _class_counts(test_df["target"].to_numpy(dtype=np.int64))

    if require_all_classes:
        for split_name, counts in (
            ("train", train_counts),
            ("valid", valid_counts),
            ("test", test_counts),
        ):
            missing = _missing_classes(counts)
            if missing:
                raise SplitError(
                    f"Insufficient class support in '{split_name}': missing classes {missing}. "
                    f"Counts={counts}. Check horizon, threshold2_raw, or dataset size."
                )

    def _partition_summary(part: pd.DataFrame, counts: dict[str, int]) -> dict[str, Any]:
        return {
            "row_count": len(part),
            "event_index_min": int(part["event_index"].min()),
            "event_index_max": int(part["event_index"].max()),
            "label_end_index_max": int(part["label_end_index"].max()),
            "time_seconds_min": float(part["time_seconds"].min()),
            "time_seconds_max": float(part["time_seconds"].max()),
            "class_counts": counts,
        }

    audit: dict[str, Any] = {
        "raw_n": raw_n,
        "horizon_events": config.labels.horizon_events,
        "boundaries_raw": {"b1": b1, "b2": b2, "n": raw_n},
        "eligible_rows_before_purge": len(table),
        "purged_rows": {
            "train_to_valid_boundary": purged_train_boundary,
            "valid_to_test_boundary": purged_valid_boundary,
            "test_tail_boundary": purged_test_boundary,
        },
        "invariants": {
            "disjoint_event_indices": True,
            "max_train_label_end_lt_min_valid_event": max_train_end < min_valid_idx,
            "max_valid_label_end_lt_min_test_event": max_valid_end < min_test_idx,
        },
        "partitions": {
            "train": _partition_summary(train_df, train_counts),
            "valid": _partition_summary(valid_df, valid_counts),
            "test": _partition_summary(test_df, test_counts),
        },
    }

    return SplitBundle(train=train_df, valid=valid_df, test=test_df, audit=audit)
