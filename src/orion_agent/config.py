"""Load the pipeline config and fingerprint it for results manifests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "pipeline.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    cfg["_path"] = str(path)
    cfg["_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return cfg


def repo_path(p: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
