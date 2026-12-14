"""End-to-end CLI and pipeline tests using a deterministic synthetic fixture."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from lob_ml.cli import main as cli_main

_SPEC = importlib.util.spec_from_file_location(
    "make_synthetic_fixture",
    Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic_fixture.py",
)
assert _SPEC and _SPEC.loader
_FIXTURE_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["make_synthetic_fixture"] = _FIXTURE_MOD
_SPEC.loader.exec_module(_FIXTURE_MOD)
generate_synthetic_lobster = _FIXTURE_MOD.generate_synthetic_lobster


def test_end_to_end_cli_validate_and_run_synthetic(tmp_path: Path) -> None:
    data_dir = tmp_path / "fixture"
    runs_dir = tmp_path / "runs"
    msg_p, book_p = generate_synthetic_lobster(data_dir, num_rows=1800, depth=10, seed=42)

    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        f"""seed: 42
data:
  ticker: SYNTH
  date: "2026-01-02"
  depth: 10
  message_path: "{msg_p.as_posix()}"
  orderbook_path: "{book_p.as_posix()}"
  synthetic: true
features:
  imbalance_levels: [1, 5, 10]
  return_lags: [1, 10, 50]
  volatility_window: 50
  trade_window: 100
  sets: [full, imbalance_only]
labels:
  horizon_events: 20
  threshold2_raw: 0
split:
  train_fraction: 0.60
  validation_fraction: 0.20
  test_fraction: 0.20
models:
  majority: {{}}
  logistic: {{C: 1.0, max_iter: 500, class_weight: balanced}}
  boosting: {{learning_rate: 0.1, max_iter: 30, max_leaf_nodes: 15, min_samples_leaf: 20, l2_regularization: 1.0, early_stopping: false}}
  mlp: {{hidden: [32, 16], dropout: 0.1, lr: 0.002, weight_decay: 0.0001, batch_size: 128, epochs: 4, patience: 2, device: cpu}}
  balance_learned_models: true
output:
  root: "{runs_dir.as_posix()}"
  save_predictions: true
""",
        encoding="utf-8",
    )

    rc_val = cli_main(["validate", "--config", str(cfg_path), "--synthetic"])
    assert rc_val == 0

    rc_run = cli_main(["run", "--config", str(cfg_path), "--synthetic"])
    assert rc_run == 0

    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir() and "validate" not in p.name]
    assert len(run_dirs) == 1
    out = run_dirs[0]

    for rel in (
        "config_resolved.yaml",
        "manifest.json",
        "data_quality.json",
        "split_audit.json",
        "feature_schema.json",
        "metrics.csv",
        "metrics.json",
        "diagnostics.json",
        "mlp_history.csv",
        "predictions_test.csv",
        "summary.md",
        "run.log",
        "models/majority.joblib",
        "models/logistic_imbalance_only.joblib",
        "models/logistic_full.joblib",
        "models/boosting.joblib",
        "models/mlp_state.pt",
        "models/mlp_scaler.joblib",
        "models/mlp_config.json",
        "plots/class_distribution.png",
        "plots/model_comparison_valid.png",
        "plots/model_comparison_test.png",
        "plots/confusion_matrices_valid.png",
        "plots/confusion_matrices_test.png",
        "plots/mlp_learning_curve.png",
        "plots/error_diagnostics_test.png",
    ):
        assert (out / rel).exists(), f"Missing expected artifact: {rel}"

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True
    assert manifest["quick_smoke"] is False

    audit = json.loads((out / "split_audit.json").read_text(encoding="utf-8"))
    assert audit["invariants"]["max_train_label_end_lt_min_valid_event"] is True
    assert audit["invariants"]["max_valid_label_end_lt_min_test_event"] is True

    metrics_df = pd.read_csv(out / "metrics.csv")
    assert set(metrics_df["model_id"]) == {
        "majority",
        "logistic_imbalance_only",
        "logistic_full",
        "boosting",
        "mlp",
    }
    assert set(metrics_df["split"]) == {"valid", "test"}

    summary_txt = (out / "summary.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DATA RUN" in summary_txt
