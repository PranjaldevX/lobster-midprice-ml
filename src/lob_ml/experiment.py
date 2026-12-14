"""End-to-end experiment orchestration: validation, features, labels, splits, models, and artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lob_ml.config import ExperimentConfig
from lob_ml.data import load_lobster, validate_and_segment
from lob_ml.evaluate import (
    build_summary_markdown,
    compute_classification_metrics,
    compute_failure_diagnostics,
    generate_all_plots,
    metrics_to_flat_dataframe,
)
from lob_ml.features import build_features, get_feature_columns
from lob_ml.labels import CLASS_TO_ID, ID_TO_CLASS, build_labels
from lob_ml.models import fit_boosting, fit_logistic, fit_majority, predict_sklearn
from lob_ml.neural import predict_mlp, train_mlp_and_save
from lob_ml.split import chronological_split
from lob_ml.utils import (
    config_hash,
    configure_run_logger,
    get_git_status,
    get_package_versions,
    make_run_dir,
    set_seed,
    sha256_file,
    write_json,
    write_yaml,
)


def _build_manifest(
    config: ExperimentConfig,
    *,
    run_dir: Path,
    cfg_hash: str,
    quick_smoke: bool,
    device_used: str,
) -> dict[str, Any]:
    return {
        "run_id": run_dir.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": config.data.ticker,
        "date": config.data.date,
        "depth": config.data.depth,
        "synthetic": config.data.synthetic,
        "quick_smoke": quick_smoke,
        "horizon_events": config.labels.horizon_events,
        "threshold2_raw": config.labels.threshold2_raw,
        "seed": config.seed,
        "device": device_used,
        "config_hash": cfg_hash,
        "datasets": {
            "message_path": str(config.data.message_path),
            "message_sha256": sha256_file(config.data.message_path),
            "orderbook_path": str(config.data.orderbook_path),
            "orderbook_sha256": sha256_file(config.data.orderbook_path),
        },
        "git": get_git_status(Path.cwd()),
        "package_versions": get_package_versions(),
    }


def run_validation(config: ExperimentConfig) -> tuple[Path, dict[str, Any]]:
    """Load, validate, and segment LOBSTER inputs; write data_quality.json & manifest."""
    cfg_dict = config.to_dict()
    cfg_h = config_hash(cfg_dict)
    run_dir = make_run_dir(
        config.output.root,
        config.data.ticker,
        config.labels.horizon_events,
        cfg_h,
        synthetic=config.data.synthetic,
        prefix="validate",
    )
    logger = configure_run_logger(run_dir / "run.log")
    logger.info("Running validation for %s (%s)", config.data.ticker, config.data.date)

    raw_df = load_lobster(config.data.message_path, config.data.orderbook_path, config.data.depth)
    validated_df, quality_report = validate_and_segment(raw_df, config.data.depth)

    write_yaml(run_dir / "config_resolved.yaml", cfg_dict)
    write_json(run_dir / "data_quality.json", quality_report)
    manifest = _build_manifest(
        config,
        run_dir=run_dir,
        cfg_hash=cfg_h,
        quick_smoke=False,
        device_used=config.models.mlp.device,
    )
    write_json(run_dir / "manifest.json", manifest)
    logger.info(
        "Validation passed: raw_rows=%d usable_rows=%d segments=%d",
        quality_report["raw_rows"],
        quality_report["usable_rows"],
        quality_report["segment_count"],
    )
    return run_dir, quality_report


def run_experiment(
    config: ExperimentConfig,
    *,
    quick: bool = False,
    quick_max_rows: int = 2400,
) -> Path:
    """Execute the full leakage-safe training, validation, and frozen test pipeline."""
    set_seed(config.seed)
    if quick:
        config.models.mlp.epochs = min(config.models.mlp.epochs, 3)

    cfg_dict = config.to_dict()
    cfg_h = config_hash(cfg_dict)
    run_dir = make_run_dir(
        config.output.root,
        config.data.ticker,
        config.labels.horizon_events,
        cfg_h,
        quick=quick,
        synthetic=config.data.synthetic,
    )
    models_dir = run_dir / "models"
    plots_dir = run_dir / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    logger = configure_run_logger(run_dir / "run.log")
    logger.info("Starting run %s (synthetic=%s, quick=%s)", run_dir.name, config.data.synthetic, quick)

    # 1. Ingestion & Validation
    raw_df = load_lobster(config.data.message_path, config.data.orderbook_path, config.data.depth)
    if quick and len(raw_df) > quick_max_rows:
        logger.info("Quick mode: slicing contiguous prefix of %d / %d raw rows.", quick_max_rows, len(raw_df))
        raw_df = raw_df.iloc[:quick_max_rows].reset_index(drop=True)

    raw_n = len(raw_df)
    validated_df, quality_report = validate_and_segment(raw_df, config.data.depth)

    # 2. Labels (before dropping warm-up/invalid feature rows!) & Causal Features
    labels_df = build_labels(
        validated_df,
        horizon_events=config.labels.horizon_events,
        threshold2_raw=config.labels.threshold2_raw,
    )
    features_df = build_features(validated_df, config)

    # Merge strictly by original event_index
    full_cols = get_feature_columns("full", config)
    imb_cols = get_feature_columns("imbalance_only", config)

    merged = pd.concat(
        [
            features_df[["event_index", "time_seconds", "segment_id", "has_valid_features"] + full_cols],
            labels_df[["mid2_raw", "target", "label_end_index", "has_valid_label"]],
        ],
        axis=1,
    )
    merged.insert(0, "ticker", config.data.ticker)
    merged.insert(1, "date", str(config.data.date))

    post_label_count = int(merged["has_valid_label"].sum())
    eligible_mask = merged["has_valid_label"] & merged["has_valid_features"]
    eligible_df = merged.loc[eligible_mask].drop(columns=["has_valid_label", "has_valid_features"]).reset_index(drop=True)

    quality_report["post_label_rows"] = post_label_count
    quality_report["post_feature_and_label_rows"] = int(len(eligible_df))

    if eligible_df.empty:
        raise ValueError("0 eligible rows remain after combining label and feature warm-up masks.")

    X_check = eligible_df[full_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(X_check).all():
        raise AssertionError("Non-finite values detected in eligible feature matrix.")

    # 3. Purged Chronological Split
    splits = chronological_split(eligible_df, raw_n=raw_n, config=config, require_all_classes=True)

    write_yaml(run_dir / "config_resolved.yaml", cfg_dict)
    write_json(run_dir / "data_quality.json", quality_report)
    write_json(run_dir / "split_audit.json", splits.audit)
    write_json(
        run_dir / "feature_schema.json",
        {
            "feature_sets": {"full": full_cols, "imbalance_only": imb_cols},
            "class_map": ID_TO_CLASS,
            "class_to_id": CLASS_TO_ID,
            "horizon_events": config.labels.horizon_events,
            "threshold2_raw": config.labels.threshold2_raw,
        },
    )

    y_train = splits.train["target"].to_numpy(dtype=np.int64)
    y_valid = splits.valid["target"].to_numpy(dtype=np.int64)
    y_test = splits.test["target"].to_numpy(dtype=np.int64)

    X_train_full = splits.train[full_cols].to_numpy(dtype=np.float64)
    X_valid_full = splits.valid[full_cols].to_numpy(dtype=np.float64)
    X_test_full = splits.test[full_cols].to_numpy(dtype=np.float64)

    X_train_imb = splits.train[imb_cols].to_numpy(dtype=np.float64)
    X_valid_imb = splits.valid[imb_cols].to_numpy(dtype=np.float64)
    X_test_imb = splits.test[imb_cols].to_numpy(dtype=np.float64)

    # 4. Fit Models (TRAIN only; VALID for MLP early stopping)
    logger.info("Fitting Majority, Logistic (imbalance_only & full), Boosting, and MLP...")
    maj_model, maj_warn = fit_majority(X_train_full, y_train, config.seed)
    joblib.dump(maj_model, models_dir / "majority.joblib")

    log_imb_model, log_imb_warn = fit_logistic(X_train_imb, y_train, config.models.logistic, config.seed)
    joblib.dump(log_imb_model, models_dir / "logistic_imbalance_only.joblib")

    log_full_model, log_full_warn = fit_logistic(X_train_full, y_train, config.models.logistic, config.seed)
    joblib.dump(log_full_model, models_dir / "logistic_full.joblib")

    boost_model, boost_warn = fit_boosting(
        X_train_full,
        y_train,
        config.models.boosting,
        balance=config.models.balance_learned_models,
        seed=config.seed,
    )
    joblib.dump(boost_model, models_dir / "boosting.joblib")

    mlp_bundle = train_mlp_and_save(
        X_train_full,
        y_train,
        X_valid_full,
        y_valid,
        feature_names=full_cols,
        mlp_cfg=config.models.mlp,
        balance=config.models.balance_learned_models,
        seed=config.seed,
        models_dir=models_dir,
    )
    pd.DataFrame(mlp_bundle.history).to_csv(run_dir / "mlp_history.csv", index=False)

    # 5. Evaluate VALID and Frozen TEST
    model_specs = [
        ("majority", "full", False, lambda X: predict_sklearn(maj_model, X, train_warnings=maj_warn), X_valid_full, X_test_full),
        (
            "logistic_imbalance_only",
            "imbalance_only",
            config.models.balance_learned_models,
            lambda X: predict_sklearn(log_imb_model, X, train_warnings=log_imb_warn),
            X_valid_imb,
            X_test_imb,
        ),
        (
            "logistic_full",
            "full",
            config.models.balance_learned_models,
            lambda X: predict_sklearn(log_full_model, X, train_warnings=log_full_warn),
            X_valid_full,
            X_test_full,
        ),
        (
            "boosting",
            "full",
            config.models.balance_learned_models,
            lambda X: predict_sklearn(boost_model, X, train_warnings=boost_warn),
            X_valid_full,
            X_test_full,
        ),
        (
            "mlp",
            "full",
            config.models.balance_learned_models,
            lambda X: predict_mlp(mlp_bundle.model, mlp_bundle.scaler, X, mlp_bundle.device),
            X_valid_full,
            X_test_full,
        ),
    ]

    valid_metrics: list[dict[str, Any]] = []
    test_metrics: list[dict[str, Any]] = []
    test_preds_map: dict[str, Any] = {}

    maj_val_macro: float | None = None
    maj_val_bal: float | None = None
    maj_test_macro: float | None = None
    maj_test_bal: float | None = None

    for model_id, fset, is_bal, infer_fn, X_v, X_t in model_specs:
        v_pred = infer_fn(X_v)
        t_pred = infer_fn(X_t)
        test_preds_map[model_id] = t_pred

        v_rec = compute_classification_metrics(
            y_valid,
            v_pred,
            model_id=model_id,
            split_name="valid",
            feature_set=fset,
            horizon=config.labels.horizon_events,
            seed=config.seed,
            cfg_hash=cfg_h,
            balanced_training=is_bal,
            majority_macro_f1=maj_val_macro,
            majority_bal_acc=maj_val_bal,
        )
        t_rec = compute_classification_metrics(
            y_test,
            t_pred,
            model_id=model_id,
            split_name="test",
            feature_set=fset,
            horizon=config.labels.horizon_events,
            seed=config.seed,
            cfg_hash=cfg_h,
            balanced_training=is_bal,
            majority_macro_f1=maj_test_macro,
            majority_bal_acc=maj_test_bal,
        )
        if model_id == "majority":
            maj_val_macro = v_rec["macro_f1"]
            maj_val_bal = v_rec["balanced_accuracy"]
            maj_test_macro = t_rec["macro_f1"]
            maj_test_bal = t_rec["balanced_accuracy"]

        valid_metrics.append(v_rec)
        test_metrics.append(t_rec)

    all_metrics = valid_metrics + test_metrics
    metrics_to_flat_dataframe(all_metrics).to_csv(run_dir / "metrics.csv", index=False)
    write_json(run_dir / "metrics.json", all_metrics)

    # 6. Diagnostics, Predictions & Plots
    diagnostics = compute_failure_diagnostics(
        splits.test,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        test_preds=test_preds_map,
        train_spread_bps=splits.train["spread_bps"].to_numpy(dtype=np.float64),
    )
    write_json(run_dir / "diagnostics.json", diagnostics)

    if config.output.save_predictions:
        pred_frames: list[pd.DataFrame] = []
        base_cols = splits.test[["ticker", "date", "event_index", "time_seconds", "target"]].rename(
            columns={"target": "actual_class"}
        )
        for model_id, preds in test_preds_map.items():
            part = base_cols.copy()
            part["model_id"] = model_id
            part["horizon_events"] = config.labels.horizon_events
            part["predicted_class"] = preds.y_pred
            if preds.y_proba is not None:
                part["prob_down"] = preds.y_proba[:, 0]
                part["prob_flat"] = preds.y_proba[:, 1]
                part["prob_up"] = preds.y_proba[:, 2]
            else:
                part["prob_down"] = np.nan
                part["prob_flat"] = np.nan
                part["prob_up"] = np.nan
            pred_frames.append(part)
        pd.concat(pred_frames, ignore_index=True).to_csv(run_dir / "predictions_test.csv", index=False)

    plot_files = generate_all_plots(
        plots_dir=plots_dir,
        ticker=config.data.ticker,
        date=str(config.data.date),
        horizon=config.labels.horizon_events,
        synthetic=config.data.synthetic,
        split_audit=splits.audit,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        mlp_history=mlp_bundle.history,
        diagnostics=diagnostics,
    )

    manifest = _build_manifest(
        config,
        run_dir=run_dir,
        cfg_hash=cfg_h,
        quick_smoke=quick,
        device_used=str(mlp_bundle.device),
    )
    manifest["plots"] = plot_files
    write_json(run_dir / "manifest.json", manifest)

    summary_md = build_summary_markdown(
        manifest=manifest,
        data_quality=quality_report,
        split_audit=splits.audit,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        diagnostics=diagnostics,
    )
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    logger.info("Run finished successfully. Artifacts saved to %s", run_dir)
    return run_dir
