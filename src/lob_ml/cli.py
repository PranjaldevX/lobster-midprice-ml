"""Command-line interface for LOBSTER validation and ML experiment execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from lob_ml.config import ConfigError, load_config
from lob_ml.data import DataValidationError
from lob_ml.experiment import run_experiment, run_validation
from lob_ml.split import SplitError


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--ticker", type=str, default=None, help="Override data.ticker.")
    parser.add_argument("--date", type=str, default=None, help="Override data.date (YYYY-MM-DD).")
    parser.add_argument("--message-path", type=Path, default=None, help="Override data.message_path.")
    parser.add_argument("--orderbook-path", type=Path, default=None, help="Override data.orderbook_path.")
    parser.add_argument("--output-root", type=Path, default=None, help="Override output.root directory.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=None,
        help="Explicitly mark dataset provenance as synthetic.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lob_ml.cli",
        description="Order Book Imbalance -> Mid-Price Movement Prediction Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate paired LOBSTER CSV files and write data_quality.json.")
    _add_common_args(p_val)

    p_run = sub.add_parser("run", help="Run full leakage-safe pipeline (features, labels, split, models, eval).")
    _add_common_args(p_run)
    p_run.add_argument("--horizon", type=int, default=None, help="Override labels.horizon_events.")
    p_run.add_argument("--threshold2-raw", type=int, default=None, help="Override labels.threshold2_raw.")
    p_run.add_argument("--device", type=str, choices=["cpu", "cuda"], default=None, help="Override MLP device.")
    p_run.add_argument(
        "--quick",
        action="store_true",
        help="Smoke mode: caps MLP epochs and raw prefix while preserving purge/segment invariants.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides = {
        "ticker": args.ticker,
        "date": args.date,
        "message_path": args.message_path,
        "orderbook_path": args.orderbook_path,
        "output_root": args.output_root,
        "synthetic": True if args.synthetic else None,
        "horizon": getattr(args, "horizon", None),
        "threshold2_raw": getattr(args, "threshold2_raw", None),
        "device": getattr(args, "device", None),
    }

    try:
        cfg = load_config(
            args.config,
            overrides=overrides,
            require_date=(args.command == "run"),
        )
        if args.command == "validate":
            run_dir, report = run_validation(cfg)
            print(
                f"Validation OK: raw_rows={report['raw_rows']}, "
                f"usable_rows={report['usable_rows']}, segments={report['segment_count']}\n"
                f"Artifacts: {run_dir}"
            )
            return 0

        if args.command == "run":
            run_dir = run_experiment(cfg, quick=bool(args.quick))
            print(f"Experiment complete. Run artifacts: {run_dir}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ConfigError, DataValidationError, SplitError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
