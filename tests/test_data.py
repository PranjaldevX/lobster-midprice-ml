"""Unit tests for LOBSTER ingestion, alignment, dummy prices, halts, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from lob_ml.data import DUMMY_ASK_PRICE, DUMMY_BID_PRICE, DataValidationError, load_lobster, validate_and_segment


def _write_pair(tmp_path: Path, msg_rows: list[str], book_rows: list[str]) -> tuple[Path, Path]:
    msg_p = tmp_path / "msg.csv"
    book_p = tmp_path / "book.csv"
    msg_p.write_text("\n".join(msg_rows) + "\n", encoding="utf-8")
    book_p.write_text("\n".join(book_rows) + "\n", encoding="utf-8")
    return msg_p, book_p


def _book_row_2lvl(a1: int, as1: int, b1: int, bs1: int, a2: int, as2: int, b2: int, bs2: int) -> str:
    return f"{a1},{as1},{b1},{bs1},{a2},{as2},{b2},{bs2}"


def test_pairing_duplicate_timestamps_and_large_int64(tmp_path: Path) -> None:
    oid_large = 9_000_000_000_123
    price_large = 5_000_000_000  # > int32 max
    msgs = [
        f"34200.001,1,{oid_large},100,{price_large},1",
        f"34200.001,4,{oid_large + 1},50,{price_large},-1",
        f"34200.002,3,{oid_large + 2},100,{price_large},1",
    ]
    books = [
        _book_row_2lvl(price_large + 200, 100, price_large, 300, DUMMY_ASK_PRICE, 0, DUMMY_BID_PRICE, 0),
        _book_row_2lvl(price_large + 200, 50, price_large, 300, price_large + 400, 200, price_large - 200, 200),
        _book_row_2lvl(price_large + 200, 50, price_large, 200, price_large + 400, 200, price_large - 200, 200),
    ]
    msg_p, book_p = _write_pair(tmp_path, msgs, books)
    df = load_lobster(msg_p, book_p, depth=2)

    assert len(df) == 3
    assert df["event_index"].tolist() == [0, 1, 2]
    assert int(df.loc[0, "order_id"]) == oid_large
    assert int(df.loc[0, "price_raw"]) == price_large
    assert int(df.loc[0, "ask_size_1"]) == 100
    assert int(df.loc[1, "ask_size_1"]) == 50  # paired by row index even on identical timestamp

    seg_df, q = validate_and_segment(df, depth=2)
    assert q["duplicate_timestamp_rows"] == 1
    assert q["usable_rows"] == 3
    assert q["dummy_level_counts"]["level_2"]["ask_dummy"] == 1
    assert q["dummy_level_counts"]["level_2"]["bid_dummy"] == 1
    assert seg_df["segment_id"].tolist() == [0, 0, 0]


def test_wrong_column_and_row_counts_fail_fast(tmp_path: Path) -> None:
    msgs = ["34200.0,1,1,100,1000000,1", "34200.1,1,2,100,1000000,1"]
    books = [_book_row_2lvl(1000200, 100, 1000000, 100, 1000400, 100, 999800, 100)]
    msg_p, book_p = _write_pair(tmp_path, msgs, books)
    with pytest.raises(DataValidationError, match="Row count mismatch"):
        load_lobster(msg_p, book_p, depth=2)

    # Wrong column count in book row
    books_bad = ["1000200,100,1000000,100", _book_row_2lvl(1000200, 100, 1000000, 100, 1000400, 100, 999800, 100)]
    msg_p, book_p = _write_pair(tmp_path, msgs, books_bad)
    with pytest.raises(DataValidationError, match="expected 8"):
        load_lobster(msg_p, book_p, depth=2)


def test_decreasing_timestamp_and_bad_event_fail(tmp_path: Path) -> None:
    msgs = ["34200.5,1,1,100,1000000,1", "34200.1,1,2,100,1000000,1"]
    books = [
        _book_row_2lvl(1000200, 100, 1000000, 100, 1000400, 100, 999800, 100),
        _book_row_2lvl(1000200, 100, 1000000, 100, 1000400, 100, 999800, 100),
    ]
    msg_p, book_p = _write_pair(tmp_path, msgs, books)
    with pytest.raises(DataValidationError, match="Decreasing timestamp"):
        load_lobster(msg_p, book_p, depth=2)

    msgs_bad_et = ["34200.0,99,1,100,1000000,1", "34200.1,1,2,100,1000000,1"]
    msg_p, book_p = _write_pair(tmp_path, msgs_bad_et, books)
    with pytest.raises(DataValidationError, match="Unsupported event_type"):
        load_lobster(msg_p, book_p, depth=2)


def test_halt_state_machine_and_crossed_tob(tmp_path: Path) -> None:
    valid_book = _book_row_2lvl(1000200, 100, 1000000, 100, 1000400, 100, 999800, 100)
    crossed_book = _book_row_2lvl(1000000, 100, 1000200, 100, 1000400, 100, 999800, 100)
    msgs = [
        "34200.0,1,1,100,1000000,1",    # 0: usable seg 0
        "34200.1,7,0,0,-1,0",           # 1: halt start
        "34200.2,1,2,100,1000000,1",    # 2: halted -> excluded
        "34200.3,7,0,0,0,0",            # 3: quoting-only -> stays halted
        "34200.4,1,3,100,1000000,1",    # 4: still halted -> excluded
        "34200.5,7,0,0,1,0",            # 5: resume status row -> excluded
        "34200.6,1,4,100,1000000,1",    # 6: usable seg 1
        "34200.7,1,5,100,1000000,1",    # 7: crossed tob -> excluded
        "34200.8,1,6,100,1000000,1",    # 8: usable seg 2
    ]
    books = [valid_book] * 7 + [crossed_book, valid_book]
    msg_p, book_p = _write_pair(tmp_path, msgs, books)
    df = load_lobster(msg_p, book_p, depth=2)
    seg_df, q = validate_and_segment(df, depth=2)

    assert seg_df["is_usable"].tolist() == [True, False, False, False, False, False, True, False, True]
    assert seg_df["segment_id"].tolist() == [0, -1, -1, -1, -1, -1, 1, -1, 2]
    assert q["segment_count"] == 3
    assert q["invalid_counts_by_reason"]["status_row_type_7"] == 3
    assert q["invalid_counts_by_reason"]["halted_non_status"] == 2
    assert q["invalid_counts_by_reason"]["crossed_or_locked_tob"] == 1

    # Unexpected status code fails
    msgs[1] = "34200.1,7,0,0,99,0"
    msg_p, book_p = _write_pair(tmp_path, msgs, books)
    df_bad = load_lobster(msg_p, book_p, depth=2)
    with pytest.raises(DataValidationError, match="Unexpected status price_raw=99"):
        validate_and_segment(df_bad, depth=2)
