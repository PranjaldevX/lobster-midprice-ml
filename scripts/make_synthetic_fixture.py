"""Generate deterministic synthetic LOBSTER message and orderbook CSV fixtures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DUMMY_ASK = 9999999999
DUMMY_BID = -9999999999


def generate_synthetic_lobster(
    output_dir: Path,
    *,
    num_rows: int = 3600,
    depth: int = 10,
    seed: int = 42,
    prefix: str = "synth",
    include_halt: bool = True,
) -> tuple[Path, Path]:
    """Write deterministic synthetic message and orderbook CSV pairs for testing."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    msg_path = output_dir / f"{prefix}_message_{depth}.csv"
    book_path = output_dir / f"{prefix}_orderbook_{depth}.csv"

    # Base mid-price in raw integer ticks (100_00 = $100.00 -> 1_000_000 raw)
    mid_ticks = 10_000  # 1 tick = $0.01 = 100 raw units
    t = 34200.0  # 09:30:00

    msg_lines: list[str] = []
    book_lines: list[str] = []

    halt_start = num_rows // 2 if (include_halt and num_rows >= 400) else -1
    halt_end = halt_start + 5 if halt_start > 0 else -1

    # Maintain a slowly drifting imbalance regime so UP/FLAT/DOWN all appear naturally
    for i in range(num_rows):
        # Occasional duplicate timestamps to test ordering preservation
        if i > 0 and i % 17 != 0:
            t += float(rng.uniform(0.001, 0.25))

        if halt_start > 0 and i == halt_start:
            etype, oid, size, price_raw, direction = 7, 0, 0, -1, 0
        elif halt_start > 0 and halt_start < i < halt_end:
            if i == halt_start + 2:
                etype, oid, size, price_raw, direction = 7, 0, 0, 0, 0
            else:
                etype, oid, size, price_raw, direction = 1, 10_000_000 + i, 100, mid_ticks * 100, 1
        elif halt_end > 0 and i == halt_end:
            etype, oid, size, price_raw, direction = 7, 0, 0, 1, 0
        else:
            # Regime signal alternates so all splits contain UP, FLAT, and DOWN
            regime = np.sin(2.0 * np.pi * i / 140.0)
            p_move = rng.random()
            if p_move < 0.28:
                mid_ticks += 1 if (regime + rng.normal(0, 0.35)) >= 0 else -1

            spread_ticks = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
            best_bid = (mid_ticks - spread_ticks // 2) * 100
            best_ask = best_bid + spread_ticks * 100

            # Correlate level-1 depth lightly with regime + noise
            if regime > 0.15:
                bid_s1 = int(rng.integers(250, 900))
                ask_s1 = int(rng.integers(50, 350))
            elif regime < -0.15:
                bid_s1 = int(rng.integers(50, 350))
                ask_s1 = int(rng.integers(250, 900))
            else:
                bid_s1 = int(rng.integers(100, 400))
                ask_s1 = int(rng.integers(100, 400))

            # Pick event type across 1..6
            etype = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.40, 0.15, 0.15, 0.20, 0.08, 0.02]))
            oid = int(5_000_000_000 + i)
            direction = int(1 if (regime >= 0 and rng.random() < 0.6) or (regime < 0 and rng.random() < 0.4) else -1)
            if etype in (4, 5):
                # Execution happens at resting side price
                price_raw = best_bid if direction == 1 else best_ask
                size = int(rng.integers(10, 250))
            else:
                price_raw = best_bid if direction == 1 else best_ask
                size = int(rng.integers(50, 400))

        if etype == 7 or (halt_start > 0 and halt_start <= i <= halt_end):
            # Snapshot during halt (keeps last valid quote or dummy)
            best_bid = (mid_ticks - 1) * 100
            best_ask = (mid_ticks + 1) * 100
            bid_s1 = 100
            ask_s1 = 100

        row_book: list[int] = []
        # Include dummy levels in deeper levels occasionally to test dummy filtering
        active_depth = depth - 2 if (i % 19 == 0 and depth >= 4) else depth
        for lvl in range(1, depth + 1):
            if lvl == 1:
                ap, asz, bp, bsz = best_ask, ask_s1, best_bid, bid_s1
            elif lvl <= active_depth:
                ap = best_ask + (lvl - 1) * 100
                bp = best_bid - (lvl - 1) * 100
                asz = int(rng.integers(50, 600))
                bsz = int(rng.integers(50, 600))
            else:
                ap, asz, bp, bsz = DUMMY_ASK, 0, DUMMY_BID, 0
            row_book.extend([ap, asz, bp, bsz])

        msg_lines.append(f"{t:.9f},{etype},{oid},{size},{price_raw},{direction}")
        book_lines.append(",".join(str(v) for v in row_book))

    msg_path.write_text("\n".join(msg_lines) + "\n", encoding="utf-8")
    book_path.write_text("\n".join(book_lines) + "\n", encoding="utf-8")
    return msg_path, book_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic LOBSTER test fixture.")
    parser.add_argument("--output-dir", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--rows", type=int, default=3600)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", type=str, default="synth")
    args = parser.parse_args()
    msg, book = generate_synthetic_lobster(
        args.output_dir, num_rows=args.rows, depth=args.depth, seed=args.seed, prefix=args.prefix
    )
    print(f"Generated synthetic LOBSTER pair: {msg} and {book}")


if __name__ == "__main__":
    main()
