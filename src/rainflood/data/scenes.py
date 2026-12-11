"""Scene storage: save/load the stacked dataset and iterate scenes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import resolve
from .synthetic import generate_dataset

PER_SCENE = ["truth", "sat", "radar_dbz", "nwp", "nwp_rh", "gauge_idx", "gauge_obs", "flood"]


def save_scenes(cfg: dict, path: Path | None = None) -> Path:
    path = Path(path or resolve(cfg, "scenes"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **generate_dataset(cfg))
    return path


def load_scenes(cfg: dict, path: Path | None = None) -> list[dict]:
    path = Path(path or resolve(cfg, "scenes"))
    if not path.exists():
        save_scenes(cfg, path)
    z = np.load(path)
    arrays = {k: z[k] for k in PER_SCENE}  # decompress each array once (NpzFile re-reads on every access)
    static = z["static"]
    n = arrays["truth"].shape[0]
    return [dict({k: arrays[k][i] for k in PER_SCENE}, static=static, id=f"scene-{i:03d}") for i in range(n)]
