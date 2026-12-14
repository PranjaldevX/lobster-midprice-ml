"""Shared utilities for determinism, hashing, serialization, and run directories."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it all in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    """Write JSON to disk with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
        handle.write("\n")


def write_yaml(path: Path, payload: Any) -> None:
    """Write YAML to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def config_hash(payload: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 hash of a config dictionary."""
    encoded = json.dumps(payload, sort_keys=True, default=_json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:8]


def make_run_dir(
    root: Path,
    ticker: str,
    horizon: int,
    cfg_hash: str,
    *,
    quick: bool = False,
    synthetic: bool = False,
    prefix: str | None = None,
) -> Path:
    """Create a unique, non-overwriting run directory under `root`."""
    root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tags = [ts]
    if prefix:
        tags.append(prefix)
    tags.append(ticker.lower())
    tags.append(f"h{horizon}")
    if synthetic:
        tags.append("synth")
    if quick:
        tags.append("quick")
    tags.append(cfg_hash)
    base_name = "_".join(tags)
    candidate = root / base_name
    counter = 1
    while candidate.exists():
        candidate = root / f"{base_name}_{counter}"
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def get_git_status(repo_dir: Path) -> dict[str, Any]:
    """Capture Git commit hash and dirty state when inside a Git repository."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"available": True, "commit": commit, "dirty": bool(dirty_out)}
    except Exception:
        return {"available": False, "commit": None, "dirty": None}


def get_package_versions() -> dict[str, str]:
    """Collect installed versions of core dependencies."""
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "joblib",
        "PyYAML",
        "matplotlib",
        "pytest",
    ]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def configure_run_logger(log_path: Path) -> logging.Logger:
    """Create a logger writing to both console and `run.log`."""
    logger = logging.getLogger(f"lob_ml.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger
