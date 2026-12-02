"""Configuration loader shared by every module."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml and resolve relative paths against the project root."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve(rel: str) -> Path:
    """Return an absolute path for a project-relative path."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


CONFIG = load_config()
