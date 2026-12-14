"""PyTorch MLP training, train-only standardization, early stopping, and checkpointing."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from lob_ml.config import MlpConfig
from lob_ml.labels import ID_TO_CLASS
from lob_ml.models import ModelPredictions
from lob_ml.utils import write_json


class LobMLP(nn.Module):
    """Compact feed-forward MLP producing raw 3-class logits [DOWN, FLAT, UP]."""

    def __init__(self, input_dim: int, hidden: list[int], dropout: float, num_classes: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for width in hidden:
            layers.append(nn.Linear(prev_dim, width))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = width
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class MlpBundle:
    model: LobMLP
    scaler: StandardScaler
    config: dict[str, Any]
    history: list[dict[str, Any]]
    device: torch.device


def resolve_torch_device(requested: str) -> torch.device:
    """Resolve PyTorch device; fail explicitly if CUDA is requested when unavailable."""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Device 'cuda' was requested, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported torch device {requested!r}.")


def predict_mlp(
    model: LobMLP,
    scaler: StandardScaler,
    X: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 1024,
) -> ModelPredictions:
    """Run eval-mode inference returning class predictions and softmax probabilities."""
    t0 = time.perf_counter()
    X_scaled = scaler.transform(X).astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(X_scaled))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    probs_list: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)

    y_proba = np.vstack(probs_list).astype(np.float64)
    row_sums = y_proba.sum(axis=1, keepdims=True)
    y_proba = np.divide(y_proba, row_sums, out=y_proba, where=row_sums > 0.0)
    y_pred = np.argmax(y_proba, axis=1).astype(np.int64)
    elapsed = time.perf_counter() - t0
    return ModelPredictions(y_pred=y_pred, y_proba=y_proba, elapsed_seconds=elapsed)


def train_mlp_and_save(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    feature_names: list[str],
    mlp_cfg: MlpConfig,
    *,
    balance: bool,
    seed: int,
    models_dir: Path,
) -> MlpBundle:
    """Train LobMLP on TRAIN only, select best checkpoint by VALID macro F1, and save artifacts."""
    device = resolve_torch_device(mlp_cfg.device)
    models_dir.mkdir(parents=True, exist_ok=True)
    state_path = models_dir / "mlp_state.pt"
    scaler_path = models_dir / "mlp_scaler.joblib"
    cfg_path = models_dir / "mlp_config.json"

    # Train-only standardization
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_valid_s = scaler.transform(X_valid).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_train_s),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    valid_ds = TensorDataset(
        torch.from_numpy(X_valid_s),
        torch.from_numpy(y_valid.astype(np.int64)),
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=mlp_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=max(mlp_cfg.batch_size, 1024),
        shuffle=False,
        num_workers=0,
    )

    model = LobMLP(
        input_dim=X_train.shape[1],
        hidden=list(mlp_cfg.hidden),
        dropout=float(mlp_cfg.dropout),
        num_classes=3,
    ).to(device)

    weight_tensor: torch.Tensor | None = None
    if balance:
        counts = np.bincount(y_train.astype(np.int64), minlength=3).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError(f"Cannot compute balanced MLP weights; class counts={counts.tolist()}.")
        weights = len(y_train) / (3.0 * counts)
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    valid_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(mlp_cfg.lr),
        weight_decay=float(mlp_cfg.weight_decay),
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    min_delta = 1e-4
    history: list[dict[str, Any]] = []

    for epoch in range(1, mlp_cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_n = xb.shape[0]
            train_loss_sum += float(loss.item()) * batch_n
            train_count += batch_n

        train_loss = train_loss_sum / max(train_count, 1)

        # Validation evaluation
        model.eval()
        valid_loss_sum = 0.0
        valid_count = 0
        val_preds_list: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = valid_criterion(logits, yb)
                batch_n = xb.shape[0]
                valid_loss_sum += float(loss.item()) * batch_n
                valid_count += batch_n
                val_preds_list.append(torch.argmax(logits, dim=1).cpu().numpy())

        valid_loss = valid_loss_sum / max(valid_count, 1)
        val_preds = np.concatenate(val_preds_list)
        valid_macro_f1 = float(
            f1_score(y_valid, val_preds, labels=[0, 1, 2], average="macro", zero_division=0)
        )
        ep_elapsed = time.perf_counter() - ep_t0

        is_best = (best_epoch == 0) or (valid_macro_f1 > best_macro_f1 + min_delta)
        if is_best:
            best_macro_f1 = valid_macro_f1
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), state_path)
        else:
            epochs_without_improve += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_macro_f1": valid_macro_f1,
                "is_best": is_best,
                "elapsed_seconds": ep_elapsed,
            }
        )

        if epochs_without_improve >= mlp_cfg.patience:
            break

    # Reload best checkpoint cleanly
    state_dict = torch.load(state_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    joblib.dump(scaler, scaler_path)
    meta = {
        "input_dim": int(X_train.shape[1]),
        "hidden": list(mlp_cfg.hidden),
        "dropout": float(mlp_cfg.dropout),
        "num_classes": 3,
        "class_map": {str(k): v for k, v in ID_TO_CLASS.items()},
        "feature_names": list(feature_names),
        "best_epoch": int(best_epoch),
        "best_valid_macro_f1": float(best_macro_f1),
        "balanced_loss": bool(balance),
        "device_used": str(device),
    }
    write_json(cfg_path, meta)
    return MlpBundle(model=model, scaler=scaler, config=meta, history=history, device=device)


def load_mlp_bundle(models_dir: Path, device_str: str = "cpu") -> tuple[LobMLP, StandardScaler, dict[str, Any], torch.device]:
    """Reload saved MLP state_dict, scaler, and config for standalone verification/inference."""
    device = resolve_torch_device(device_str)
    meta = json.loads((models_dir / "mlp_config.json").read_text(encoding="utf-8"))
    scaler = joblib.load(models_dir / "mlp_scaler.joblib")
    model = LobMLP(
        input_dim=int(meta["input_dim"]),
        hidden=[int(w) for w in meta["hidden"]],
        dropout=float(meta["dropout"]),
        num_classes=int(meta["num_classes"]),
    ).to(device)
    state = torch.load(models_dir / "mlp_state.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, scaler, meta, device
