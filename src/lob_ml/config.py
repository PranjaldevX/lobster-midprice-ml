"""Configuration loading, CLI override resolution, and strict schema validation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_FEATURE_SETS = ("full", "imbalance_only")
VALID_DEVICES = ("cpu", "cuda")
DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")


class ConfigError(ValueError):
    """Raised when experiment configuration is incomplete or invalid."""


@dataclass
class DataConfig:
    ticker: str
    date: str | None
    depth: int
    message_path: Path
    orderbook_path: Path
    synthetic: bool = False


@dataclass
class FeaturesConfig:
    imbalance_levels: list[int] = field(default_factory=lambda: [1, 5, 10])
    return_lags: list[int] = field(default_factory=lambda: [1, 10, 50])
    volatility_window: int = 50
    trade_window: int = 100
    sets: list[str] = field(default_factory=lambda: ["full", "imbalance_only"])


@dataclass
class LabelsConfig:
    horizon_events: int = 20
    threshold2_raw: int = 0


@dataclass
class SplitConfig:
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20


@dataclass
class LogisticConfig:
    C: float = 1.0
    max_iter: int = 1000
    class_weight: str | None = "balanced"


@dataclass
class BoostingConfig:
    learning_rate: float = 0.10
    max_iter: int = 100
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 30
    l2_regularization: float = 1.0
    early_stopping: bool = False


@dataclass
class MlpConfig:
    hidden: list[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.10
    lr: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 512
    epochs: int = 20
    patience: int = 4
    device: str = "cpu"


@dataclass
class ModelsConfig:
    majority: dict[str, Any] = field(default_factory=dict)
    logistic: LogisticConfig = field(default_factory=LogisticConfig)
    boosting: BoostingConfig = field(default_factory=BoostingConfig)
    mlp: MlpConfig = field(default_factory=MlpConfig)
    balance_learned_models: bool = True


@dataclass
class OutputConfig:
    root: Path = Path("runs")
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    seed: int
    data: DataConfig
    features: FeaturesConfig
    labels: LabelsConfig
    split: SplitConfig
    models: ModelsConfig
    output: OutputConfig

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a YAML/JSON-friendly dictionary."""
        raw = asdict(self)
        raw["data"]["message_path"] = str(self.data.message_path)
        raw["data"]["orderbook_path"] = str(self.data.orderbook_path)
        raw["output"]["root"] = str(self.output.root)
        return raw


def infer_date_from_paths(message_path: Path, orderbook_path: Path) -> str | None:
    """Attempt to extract YYYY-MM-DD from LOBSTER filename or parent folder."""
    for candidate in (
        message_path.name,
        orderbook_path.name,
        message_path.parent.name,
        orderbook_path.parent.name,
    ):
        match = DATE_PATTERN.search(candidate)
        if match:
            return match.group(1)
    return None


def validate_config(cfg: ExperimentConfig) -> None:
    """Validate all configuration invariants; raise ConfigError on violation."""
    if not cfg.data.ticker or not cfg.data.ticker.strip():
        raise ConfigError("data.ticker must be a non-empty string.")
    if cfg.data.date is None or not str(cfg.data.date).strip():
        raise ConfigError(
            "data.date could not be resolved from config or LOBSTER filenames. "
            "Set data.date explicitly (YYYY-MM-DD) or pass --date."
        )
    if cfg.data.depth < 1:
        raise ConfigError(f"data.depth must be >= 1, got {cfg.data.depth}.")

    if not cfg.features.imbalance_levels:
        raise ConfigError("features.imbalance_levels must not be empty.")
    if any(lvl < 1 for lvl in cfg.features.imbalance_levels):
        raise ConfigError("All features.imbalance_levels must be >= 1.")
    if max(cfg.features.imbalance_levels) > cfg.data.depth:
        raise ConfigError(
            f"Requested imbalance level {max(cfg.features.imbalance_levels)} exceeds "
            f"configured book depth {cfg.data.depth}."
        )
    if not cfg.features.return_lags or any(lag < 1 for lag in cfg.features.return_lags):
        raise ConfigError("features.return_lags must contain positive integers.")
    if cfg.features.volatility_window < 2:
        raise ConfigError("features.volatility_window must be >= 2 (ddof=1 sample std).")
    if cfg.features.trade_window < 1:
        raise ConfigError("features.trade_window must be >= 1.")
    if not cfg.features.sets or any(s not in VALID_FEATURE_SETS for s in cfg.features.sets):
        raise ConfigError(
            f"features.sets must be a non-empty subset of {VALID_FEATURE_SETS}, got {cfg.features.sets}."
        )

    if cfg.labels.horizon_events < 1:
        raise ConfigError(f"labels.horizon_events must be >= 1, got {cfg.labels.horizon_events}.")
    if cfg.labels.threshold2_raw < 0:
        raise ConfigError(f"labels.threshold2_raw must be >= 0, got {cfg.labels.threshold2_raw}.")

    fracs = (
        cfg.split.train_fraction,
        cfg.split.validation_fraction,
        cfg.split.test_fraction,
    )
    if any(f <= 0.0 for f in fracs):
        raise ConfigError(f"All split fractions must be > 0, got {fracs}.")
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ConfigError(f"Split fractions must sum to 1.0, got {sum(fracs):.6f}.")

    if cfg.models.balance_learned_models:
        if cfg.models.logistic.class_weight != "balanced":
            raise ConfigError(
                "Inconsistent class weighting: balance_learned_models=true requires "
                "models.logistic.class_weight='balanced'."
            )
    else:
        if cfg.models.logistic.class_weight is not None:
            raise ConfigError(
                "Inconsistent class weighting: balance_learned_models=false requires "
                "models.logistic.class_weight=null."
            )

    if cfg.models.boosting.early_stopping:
        raise ConfigError(
            "models.boosting.early_stopping must be false to prevent internal random splitting."
        )
    if cfg.models.mlp.device not in VALID_DEVICES:
        raise ConfigError(
            f"models.mlp.device must be one of {VALID_DEVICES}, got {cfg.models.mlp.device!r}."
        )
    if cfg.models.mlp.epochs < 1 or cfg.models.mlp.batch_size < 1 or cfg.models.mlp.patience < 1:
        raise ConfigError("MLP epochs, batch_size, and patience must all be >= 1.")
    if not cfg.models.mlp.hidden or any(h < 1 for h in cfg.models.mlp.hidden):
        raise ConfigError("MLP hidden layer widths must be positive integers.")


def load_config(
    config_path: str | Path,
    *,
    overrides: dict[str, Any] | None = None,
    require_date: bool = True,
) -> ExperimentConfig:
    """Load YAML configuration, apply optional CLI overrides, and validate."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration file {path} must parse to a mapping.")

    overrides = overrides or {}
    data_raw = dict(raw.get("data", {}))
    features_raw = dict(raw.get("features", {}))
    labels_raw = dict(raw.get("labels", {}))
    split_raw = dict(raw.get("split", {}))
    models_raw = dict(raw.get("models", {}))
    output_raw = dict(raw.get("output", {}))

    for key in ("ticker", "date", "depth", "message_path", "orderbook_path", "synthetic"):
        if key in overrides and overrides[key] is not None:
            data_raw[key] = overrides[key]
    if overrides.get("horizon") is not None:
        labels_raw["horizon_events"] = int(overrides["horizon"])
    if overrides.get("threshold2_raw") is not None:
        labels_raw["threshold2_raw"] = int(overrides["threshold2_raw"])
    if overrides.get("output_root") is not None:
        output_raw["root"] = overrides["output_root"]

    mlp_raw = dict(models_raw.get("mlp", {}))
    if overrides.get("device") is not None:
        mlp_raw["device"] = overrides["device"]
    if overrides.get("epochs") is not None:
        mlp_raw["epochs"] = int(overrides["epochs"])

    msg_path = Path(data_raw["message_path"])
    book_path = Path(data_raw["orderbook_path"])
    resolved_date = data_raw.get("date")
    if not resolved_date:
        resolved_date = infer_date_from_paths(msg_path, book_path)

    cfg = ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=DataConfig(
            ticker=str(data_raw["ticker"]),
            date=str(resolved_date) if resolved_date else None,
            depth=int(data_raw["depth"]),
            message_path=msg_path,
            orderbook_path=book_path,
            synthetic=bool(data_raw.get("synthetic", False)),
        ),
        features=FeaturesConfig(
            imbalance_levels=[int(x) for x in features_raw.get("imbalance_levels", [1, 5, 10])],
            return_lags=[int(x) for x in features_raw.get("return_lags", [1, 10, 50])],
            volatility_window=int(features_raw.get("volatility_window", 50)),
            trade_window=int(features_raw.get("trade_window", 100)),
            sets=[str(s) for s in features_raw.get("sets", ["full", "imbalance_only"])],
        ),
        labels=LabelsConfig(
            horizon_events=int(labels_raw.get("horizon_events", 20)),
            threshold2_raw=int(labels_raw.get("threshold2_raw", 0)),
        ),
        split=SplitConfig(
            train_fraction=float(split_raw.get("train_fraction", 0.60)),
            validation_fraction=float(split_raw.get("validation_fraction", 0.20)),
            test_fraction=float(split_raw.get("test_fraction", 0.20)),
        ),
        models=ModelsConfig(
            majority=dict(models_raw.get("majority", {})),
            logistic=LogisticConfig(**dict(models_raw.get("logistic", {}))),
            boosting=BoostingConfig(**dict(models_raw.get("boosting", {}))),
            mlp=MlpConfig(**mlp_raw),
            balance_learned_models=bool(models_raw.get("balance_learned_models", True)),
        ),
        output=OutputConfig(
            root=Path(output_raw.get("root", "runs")),
            save_predictions=bool(output_raw.get("save_predictions", True)),
        ),
    )

    if require_date:
        validate_config(cfg)
    else:
        # Allow `validate` subcommand even if date wasn't resolved until inspection
        if cfg.data.date is None:
            cfg.data.date = "UNKNOWN"
            validate_config(cfg)
            cfg.data.date = None
        else:
            validate_config(cfg)
    return cfg
