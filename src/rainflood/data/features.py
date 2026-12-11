"""Turn a raw scene into model-ready arrays (torch-free)."""
from __future__ import annotations

import numpy as np

from ..fusion.fusion import fuse_precip, radar_dbz_to_rain

HIST_CH = 10   # fused, radar, sat, gauge_idw, nwp, nwp_rh + 4 static
FUT_CH = 6     # nwp, nwp_rh + 4 static
INUN_CH = 7    # log past accum, log fcst accum, log fcst max + 4 static


def _l(x):
    return np.log1p(np.maximum(x, 0)).astype(np.float32)


def build_sample(scene: dict, cfg: dict) -> dict:
    Th, Tf = cfg["time"]["history_steps"], cfg["time"]["forecast_steps"]
    dt = cfg["time"]["step_minutes"] / 60.0
    st = scene["static"]
    hist, fused_seq = [], []
    for t in range(Th):
        radar = radar_dbz_to_rain(scene["radar_dbz"][t])
        fused, gfield = fuse_precip(scene["sat"][t], radar, scene["gauge_idx"],
                                    scene["gauge_obs"][t], cfg["fusion"]["weights"])
        fused_seq.append(fused)
        chans = [_l(fused), _l(radar), _l(scene["sat"][t]), _l(gfield),
                 _l(scene["nwp"][t]), scene["nwp_rh"][t].astype(np.float32)]
        hist.append(np.concatenate([np.stack(chans), st]))
    fut = [np.concatenate([np.stack([_l(scene["nwp"][Th + k]), scene["nwp_rh"][Th + k]]), st])
           for k in range(Tf)]
    fused_seq = np.stack(fused_seq)
    out = dict(
        x_hist=np.stack(hist).astype(np.float32),
        x_fut=np.stack(fut).astype(np.float32),
        fused_seq=fused_seq,
        past_accum=(fused_seq.sum(0) * dt).astype(np.float32),
        nwp_future=scene["nwp"][Th : Th + Tf],
        static=st,
    )
    if "truth" in scene:
        out["y_rain"] = scene["truth"][Th : Th + Tf].astype(np.float32)
        out["y_flood"] = scene["flood"].astype(np.float32)
    return out


def inundation_features(past_accum, rain_future, static, dt_hours: float) -> np.ndarray:
    """(7, H, W) input of the inundation model from past accumulation + forecast rain (Tf,H,W)."""
    fut_acc = rain_future.sum(0) * dt_hours
    fut_max = rain_future.max(0)
    return np.concatenate([np.stack([_l(past_accum), _l(fut_acc), _l(fut_max)]), static]).astype(np.float32)
