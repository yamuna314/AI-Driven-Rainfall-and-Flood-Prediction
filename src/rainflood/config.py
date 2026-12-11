"""Configuration loading and path helpers."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path or os.environ.get("RAINFLOOD_CONFIG", ROOT / "config" / "config.yaml"))
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["domain"]["grid_size"] % 4:
        raise ValueError("domain.grid_size must be divisible by 4")
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Absolute path for an entry in cfg['paths']."""
    return ROOT / cfg["paths"][key]


def bounds(cfg: dict) -> list[list[float]]:
    d = cfg["domain"]
    return [[d["lat_min"], d["lon_min"]], [d["lat_max"], d["lon_max"]]]
