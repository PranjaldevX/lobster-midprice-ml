"""Evaluation metrics, confusion matrices, failure diagnostics, plots, and summary reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from lob_ml.labels import CLASS_NAMES
from lob_ml.models import ModelPredictions


def compute_classification_metrics(
    y_true: np.ndarray,
    preds: ModelPredictions,
    *,
    model_id: str,
    split_name: str,
    feature_set: str,
    horizon: int,
    seed: int,
    cfg_hash: str,
    balanced_training: bool,
    majority_macro_f1: float | None = None,
    majority_bal_acc: float | None = None,
) -> dict[str, Any]:
    """Compute standardized 3-class metrics and confusion matrices for one model/split."""
    y_pred = preds.y_pred
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = float(report["macro avg"]["f1-score"])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    pred_counts = {name: int((y_pred == idx).sum()) for idx, name in enumerate(CLASS_NAMES)}
    zero_pred_classes = [name for name, cnt in pred_counts.items() if cnt == 0]

    loss_val: float | None = None
    if preds.y_proba is not None:
        loss_val = float(log_loss(y_true, preds.y_proba, labels=[0, 1, 2]))

    record: dict[str, Any] = {
        "split": split_name,
        "model_id": model_id,
        "feature_set": feature_set,
        "horizon_events": horizon,
        "seed": seed,
        "config_hash": cfg_hash,
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "log_loss": loss_val,
        "balanced_training": balanced_training,
        "macro_f1_delta_vs_majority_pp": (
            (macro_f1 - majority_macro_f1) * 100.0 if majority_macro_f1 is not None else 0.0
        ),
        "balanced_acc_delta_vs_majority_pp": (
            (bal_acc - majority_bal_acc) * 100.0 if majority_bal_acc is not None else 0.0
        ),
        "inference_seconds": float(preds.elapsed_seconds),
        "zero_predicted_classes": zero_pred_classes,
        "warnings": list(preds.warnings),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
    }

    for name in CLASS_NAMES:
        cls_metrics = report[name]
        key = name.lower()
        record[f"{key}_precision"] = float(cls_metrics["precision"])
        record[f"{key}_recall"] = float(cls_metrics["recall"])
        record[f"{key}_f1"] = float(cls_metrics["f1-score"])
        record[f"{key}_support"] = int(cls_metrics["support"])
        record[f"{key}_predicted"] = pred_counts[name]

    return record


def metrics_to_flat_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten metric dicts into a clean tabular DataFrame for `metrics.csv`."""
    flat_rows: list[dict[str, Any]] = []
    for rec in records:
        row = {
            k: v
            for k, v in rec.items()
            if k not in ("confusion_matrix", "confusion_matrix_normalized", "warnings", "zero_predicted_classes")
        }
        row["zero_predicted_classes"] = ";".join(rec["zero_predicted_classes"])
        row["warning_count"] = len(rec["warnings"])
        flat_rows.append(row)
    return pd.DataFrame(flat_rows)


def compute_failure_diagnostics(
    test_df: pd.DataFrame,
    valid_metrics: list[dict[str, Any]],
    test_metrics: list[dict[str, Any]],
    test_preds: dict[str, ModelPredictions],
    train_spread_bps: np.ndarray,
) -> dict[str, Any]:
    """Compute DOWN<->UP vs FLAT errors, non-FLAT subset metrics, time blocks, spread buckets, and ablation."""
    y_test = test_df["target"].to_numpy(dtype=np.int64)
    test_spread = test_df["spread_bps"].to_numpy(dtype=np.float64)

    per_model_errors: dict[str, Any] = {}
    non_flat_mask = y_test != 1

    # Train-derived spread quantile bin edges
    quantiles = np.quantile(train_spread_bps, [0.0, 0.25, 0.50, 0.75, 1.0])
    edges = np.unique(quantiles)

    for model_id, preds in test_preds.items():
        y_hat = preds.y_pred
        down_to_up = int(((y_test == 0) & (y_hat == 2)).sum())
        up_to_down = int(((y_test == 2) & (y_hat == 0)).sum())
        flat_related_errors = int((((y_test == 1) | (y_hat == 1)) & (y_test != y_hat)).sum())
        total_errors = int((y_test != y_hat).sum())

        non_flat_acc = (
            float(accuracy_score(y_test[non_flat_mask], y_hat[non_flat_mask]))
            if np.any(non_flat_mask)
            else None
        )

        # 4 chronological test blocks
        block_stats: list[dict[str, Any]] = []
        indices = np.arange(len(y_test))
        for b_idx, blk in enumerate(np.array_split(indices, 4), start=1):
            if len(blk) == 0:
                continue
            yt_b = y_test[blk]
            yp_b = y_hat[blk]
            block_stats.append(
                {
                    "block": b_idx,
                    "support": int(len(blk)),
                    "error_rate": float((yt_b != yp_b).mean()),
                    "macro_f1": float(f1_score(yt_b, yp_b, labels=[0, 1, 2], average="macro", zero_division=0)),
                }
            )

        # Spread buckets using train-derived quantile edges
        spread_stats: list[dict[str, Any]] = []
        if len(edges) >= 2:
            for j in range(len(edges) - 1):
                lo, hi = float(edges[j]), float(edges[j + 1])
                if j == 0:
                    bmask = test_spread <= hi
                elif j == len(edges) - 2:
                    bmask = test_spread > lo
                else:
                    bmask = (test_spread > lo) & (test_spread <= hi)
                cnt = int(bmask.sum())
                if cnt == 0:
                    continue
                yt_s = y_test[bmask]
                yp_s = y_hat[bmask]
                spread_stats.append(
                    {
                        "bucket": f"({lo:.3f}, {hi:.3f}]" if j > 0 else f"<= {hi:.3f}",
                        "support": cnt,
                        "error_rate": float((yt_s != yp_s).mean()),
                        "macro_f1": float(
                            f1_score(yt_s, yp_s, labels=[0, 1, 2], average="macro", zero_division=0)
                        ),
                    }
                )
        else:
            spread_stats.append(
                {
                    "bucket": f"all ({float(edges[0]):.3f})",
                    "support": int(len(y_test)),
                    "error_rate": float((y_test != y_hat).mean()),
                    "macro_f1": float(f1_score(y_test, y_hat, labels=[0, 1, 2], average="macro", zero_division=0)),
                }
            )

        per_model_errors[model_id] = {
            "total_errors": total_errors,
            "down_to_up_errors": down_to_up,
            "up_to_down_errors": up_to_down,
            "extreme_polarity_reversal_errors": down_to_up + up_to_down,
            "flat_boundary_errors": flat_related_errors,
            "non_flat_true_support": int(non_flat_mask.sum()),
            "non_flat_accuracy": non_flat_acc,
            "chronological_blocks": block_stats,
            "spread_buckets": spread_stats,
        }

    # Ablation comparison: logistic_imbalance_only vs logistic_full
    def _find(records: list[dict[str, Any]], mid: str) -> dict[str, Any] | None:
        return next((r for r in records if r["model_id"] == mid), None)

    ablation: dict[str, Any] = {}
    for split_lbl, recs in (("valid", valid_metrics), ("test", test_metrics)):
        imb_rec = _find(recs, "logistic_imbalance_only")
        full_rec = _find(recs, "logistic_full")
        if imb_rec and full_rec:
            ablation[split_lbl] = {
                "imbalance_only_macro_f1": imb_rec["macro_f1"],
                "full_macro_f1": full_rec["macro_f1"],
                "macro_f1_gain_pp": (full_rec["macro_f1"] - imb_rec["macro_f1"]) * 100.0,
                "imbalance_only_balanced_acc": imb_rec["balanced_accuracy"],
                "full_balanced_acc": full_rec["balanced_accuracy"],
                "balanced_acc_gain_pp": (full_rec["balanced_accuracy"] - imb_rec["balanced_accuracy"]) * 100.0,
            }

    return {
        "train_spread_bps_edges": [float(e) for e in edges],
        "ablation_logistic_imbalance_vs_full": ablation,
        "per_model_test_diagnostics": per_model_errors,
    }


def _title_prefix(ticker: str, date: str, horizon: int, split_label: str, synthetic: bool) -> str:
    tag = "[SYNTHETIC] " if synthetic else ""
    return f"{tag}{ticker} | {date} | H={horizon} | {split_label}"


def generate_all_plots(
    *,
    plots_dir: Path,
    ticker: str,
    date: str,
    horizon: int,
    synthetic: bool,
    split_audit: dict[str, Any],
    valid_metrics: list[dict[str, Any]],
    test_metrics: list[dict[str, Any]],
    mlp_history: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> list[str]:
    """Generate PNG evaluation plots from actual run outputs."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Class distribution across splits
    fig, ax = plt.subplots(figsize=(7, 4.5))
    splits = ("train", "valid", "test")
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    for idx, sp in enumerate(splits):
        counts = split_audit["partitions"][sp]["class_counts"]
        total = max(sum(counts.values()), 1)
        props = [counts[c] / total for c in CLASS_NAMES]
        bars = ax.bar(x + (idx - 1) * width, props, width, label=f"{sp.upper()} (n={total})")
        for bar, c_name in zip(bars, CLASS_NAMES):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{counts[c_name]}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Class Proportion")
    ax.set_title(_title_prefix(ticker, date, horizon, "TRAIN/VALID/TEST Class Distribution", synthetic))
    ax.legend()
    fig.tight_layout()
    p1 = plots_dir / "class_distribution.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    generated.append(p1.name)

    # 2 & 3. Model comparison plots (VALID and TEST)
    for sp_name, recs in (("VALID", valid_metrics), ("TEST", test_metrics)):
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        m_ids = [r["model_id"] for r in recs]
        macro_vals = [r["macro_f1"] for r in recs]
        bal_vals = [r["balanced_accuracy"] for r in recs]
        xp = np.arange(len(m_ids))
        w = 0.35
        ax.bar(xp - w / 2, macro_vals, w, label="Macro F1")
        ax.bar(xp + w / 2, bal_vals, w, label="Balanced Accuracy")
        ax.set_xticks(xp)
        ax.set_xticklabels(m_ids, rotation=20, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(_title_prefix(ticker, date, horizon, f"{sp_name} Model Comparison", synthetic))
        ax.legend()
        fig.tight_layout()
        out_p = plots_dir / f"model_comparison_{sp_name.lower()}.png"
        fig.savefig(out_p, dpi=140)
        plt.close(fig)
        generated.append(out_p.name)

    # 4 & 5. Row-normalized confusion matrices (VALID and TEST)
    for sp_name, recs in (("VALID", valid_metrics), ("TEST", test_metrics)):
        n_models = len(recs)
        fig, axes = plt.subplots(1, n_models, figsize=(3.4 * n_models, 3.6), squeeze=False)
        for col, rec in enumerate(recs):
            ax = axes[0, col]
            cm_norm = np.array(rec["confusion_matrix_normalized"], dtype=np.float64)
            cm_raw = np.array(rec["confusion_matrix"], dtype=np.int64)
            ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
            ax.set_xticks(range(3))
            ax.set_yticks(range(3))
            ax.set_xticklabels(CLASS_NAMES, fontsize=8)
            ax.set_yticklabels(CLASS_NAMES, fontsize=8)
            ax.set_title(rec["model_id"], fontsize=9)
            if col == 0:
                ax.set_ylabel("Actual")
            ax.set_xlabel("Predicted")
            for r_i in range(3):
                for c_i in range(3):
                    val = cm_norm[r_i, c_i]
                    txt_color = "white" if val > 0.5 else "black"
                    ax.text(
                        c_i,
                        r_i,
                        f"{val:.2f}\n({cm_raw[r_i, c_i]})",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=7,
                    )
        fig.suptitle(_title_prefix(ticker, date, horizon, f"{sp_name} Confusion Matrices", synthetic), fontsize=10)
        fig.tight_layout()
        out_cm = plots_dir / f"confusion_matrices_{sp_name.lower()}.png"
        fig.savefig(out_cm, dpi=140)
        plt.close(fig)
        generated.append(out_cm.name)

    # 6. MLP learning curve
    if mlp_history:
        hist_df = pd.DataFrame(mlp_history)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
        ax1.plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss")
        ax1.plot(hist_df["epoch"], hist_df["valid_loss"], marker="s", label="Valid Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.legend()
        ax1.set_title("Loss Curve")

        ax2.plot(hist_df["epoch"], hist_df["valid_macro_f1"], marker="o", color="tab:green", label="Valid Macro F1")
        best_rows = hist_df[hist_df["is_best"]]
        if not best_rows.empty:
            best_ep = int(best_rows.iloc[-1]["epoch"])
            ax2.axvline(best_ep, linestyle="--", color="red", label=f"Best Epoch ({best_ep})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Macro F1")
        ax2.legend()
        ax2.set_title("Validation Macro F1")

        fig.suptitle(_title_prefix(ticker, date, horizon, "MLP Learning Curve (VALID)", synthetic))
        fig.tight_layout()
        out_mlp = plots_dir / "mlp_learning_curve.png"
        fig.savefig(out_mlp, dpi=140)
        plt.close(fig)
        generated.append(out_mlp.name)

    # 7. Error diagnostics on TEST (chronological blocks & spread buckets)
    diag_models = [m for m in ("logistic_full", "boosting", "mlp") if m in diagnostics["per_model_test_diagnostics"]]
    if diag_models:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for m_id in diag_models:
            blocks = diagnostics["per_model_test_diagnostics"][m_id]["chronological_blocks"]
            ax1.plot([b["block"] for b in blocks], [b["error_rate"] for b in blocks], marker="o", label=m_id)
        ax1.set_xlabel("Test Chronological Quartile")
        ax1.set_ylabel("Error Rate")
        ax1.set_title("Error Rate by Chronological Block")
        ax1.legend()

        for m_id in diag_models:
            sbuckets = diagnostics["per_model_test_diagnostics"][m_id]["spread_buckets"]
            ax2.plot(range(len(sbuckets)), [s["error_rate"] for s in sbuckets], marker="s", label=m_id)
        if diag_models:
            first_sb = diagnostics["per_model_test_diagnostics"][diag_models[0]]["spread_buckets"]
            ax2.set_xticks(range(len(first_sb)))
            ax2.set_xticklabels([s["bucket"] for s in first_sb], rotation=20, ha="right", fontsize=7)
        ax2.set_xlabel("Train-Quantile Spread Bucket (bps)")
        ax2.set_ylabel("Error Rate")
        ax2.set_title("Error Rate by Spread Bucket")
        ax2.legend()

        fig.suptitle(_title_prefix(ticker, date, horizon, "TEST Error Diagnostics", synthetic))
        fig.tight_layout()
        out_diag = plots_dir / "error_diagnostics_test.png"
        fig.savefig(out_diag, dpi=140)
        plt.close(fig)
        generated.append(out_diag.name)

    return generated


def build_summary_markdown(
    *,
    manifest: dict[str, Any],
    data_quality: dict[str, Any],
    split_audit: dict[str, Any],
    valid_metrics: list[dict[str, Any]],
    test_metrics: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> str:
    """Render an honest research summary strictly from observed run artifacts."""
    synth_note = (
        "> **SYNTHETIC DATA RUN:** This report was generated from a synthetic test fixture, "
        "not historical NASDAQ LOBSTER data.\n\n"
        if manifest["synthetic"]
        else ""
    )
    quick_note = (
        "> **QUICK SMOKE MODE:** Epoch count and/or sample rows were capped via `--quick`.\n\n"
        if manifest["quick_smoke"]
        else ""
    )

    lines = [
        f"# Experiment Summary — {manifest['ticker']} ({manifest['date']}, H={manifest['horizon_events']})",
        "",
        synth_note + quick_note + "## 1. Provenance & Design",
        f"- **Run ID:** `{manifest['run_id']}`",
        f"- **Ticker / Date / Depth:** `{manifest['ticker']}` / `{manifest['date']}` / `{manifest['depth']}` levels",
        f"- **Target:** Next `{manifest['horizon_events']}` events, `threshold2_raw={manifest['threshold2_raw']}` (`0=DOWN, 1=FLAT, 2=UP`)",
        f"- **Seed / Device:** `{manifest['seed']}` / `{manifest['device']}`",
        f"- **Raw rows -> Usable -> Eligible -> Split (Train/Valid/Test):** "
        f"`{data_quality['raw_rows']}` -> `{data_quality['usable_rows']}` -> "
        f"`{split_audit['eligible_rows_before_purge']}` -> "
        f"`{split_audit['partitions']['train']['row_count']} / "
        f"{split_audit['partitions']['valid']['row_count']} / "
        f"{split_audit['partitions']['test']['row_count']}`",
        f"- **Purged boundary rows (Train|Valid / Valid|Test / Tail):** "
        f"`{split_audit['purged_rows']['train_to_valid_boundary']} / "
        f"{split_audit['purged_rows']['valid_to_test_boundary']} / "
        f"{split_audit['purged_rows']['test_tail_boundary']}`",
        "",
        "## 2. Validation & Frozen Test Metrics",
        "",
        "| Split | Model | Feature Set | Accuracy | Macro F1 | Balanced Acc | Delta Macro F1 vs Maj (pp) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for rec in valid_metrics + test_metrics:
        lines.append(
            f"| {rec['split'].upper()} | `{rec['model_id']}` | `{rec['feature_set']}` | "
            f"{rec['accuracy']:.4f} | {rec['macro_f1']:.4f} | {rec['balanced_accuracy']:.4f} | "
            f"{rec['macro_f1_delta_vs_majority_pp']:+.2f} |"
        )

    lines.extend(["", "## 3. Feature Ablation (`logistic_imbalance_only` vs `logistic_full`)", ""])
    for sp, ab in diagnostics.get("ablation_logistic_imbalance_vs_full", {}).items():
        lines.append(
            f"- **{sp.upper()}:** Macro F1 `{ab['imbalance_only_macro_f1']:.4f}` -> "
            f"`{ab['full_macro_f1']:.4f}` (`{ab['macro_f1_gain_pp']:+.2f}` pp); "
            f"Balanced Acc `{ab['imbalance_only_balanced_acc']:.4f}` -> "
            f"`{ab['full_balanced_acc']:.4f}` (`{ab['balanced_acc_gain_pp']:+.2f}` pp)"
        )

    lines.extend(["", "## 4. Test Error Breakdown (`DOWN<->UP` vs `FLAT` Boundary)", ""])
    lines.append("| Model | Total Errors | `DOWN->UP` | `UP->DOWN` | `FLAT` Boundary Errors | Non-FLAT Acc |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m_id, d in diagnostics.get("per_model_test_diagnostics", {}).items():
        nf = f"{d['non_flat_accuracy']:.4f}" if d["non_flat_accuracy"] is not None else "n/a"
        lines.append(
            f"| `{m_id}` | {d['total_errors']} | {d['down_to_up_errors']} | {d['up_to_down_errors']} | "
            f"{d['flat_boundary_errors']} | {nf} |"
        )

    lines.extend(
        [
            "",
            "## 5. Limitations",
            "- Single-day within-session forecasting does not establish cross-day or cross-symbol generalization.",
            "- Directional classification accuracy does not incorporate transaction costs, queue position, or execution latency and is not evidence of profitability.",
        ]
    )
    return "\n".join(lines) + "\n"
