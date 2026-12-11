"""Deep-learning inference engine (loaded only if torch and checkpoints are available)."""
from __future__ import annotations

import numpy as np

from ..config import resolve
from ..data.features import inundation_features


def deep_available(cfg: dict) -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return resolve(cfg, "rainfall_ckpt").exists() and resolve(cfg, "inundation_ckpt").exists()


class DeepEngine:
    name = "deep"

    def __init__(self, cfg: dict):
        import torch
        from .networks import InundationUNet, RainfallNet

        self.torch, self.cfg = torch, cfg
        rc = torch.load(resolve(cfg, "rainfall_ckpt"), map_location="cpu")
        ic = torch.load(resolve(cfg, "inundation_ckpt"), map_location="cpu")
        self.rain_net = RainfallNet(rc["in_ch"], rc["fut_ch"], tuple(rc["hidden"]))
        self.rain_net.load_state_dict(rc["state_dict"])
        self.flood_net = InundationUNet(ic["in_ch"], ic["base"])
        self.flood_net.load_state_dict(ic["state_dict"])
        self.rain_net.eval()
        self.flood_net.eval()

    def predict(self, sample: dict) -> tuple[np.ndarray, np.ndarray]:
        torch, dt = self.torch, self.cfg["time"]["step_minutes"] / 60.0
        with torch.no_grad():
            xh = torch.from_numpy(sample["x_hist"])[None]
            xf = torch.from_numpy(sample["x_fut"])[None]
            rain = torch.expm1(self.rain_net(xh, xf))[0].numpy()
            feats = inundation_features(sample["past_accum"], rain, sample["static"], dt)
            depth = self.flood_net(torch.from_numpy(feats)[None])[0].numpy()
        return rain.astype(np.float32), depth.astype(np.float32)
