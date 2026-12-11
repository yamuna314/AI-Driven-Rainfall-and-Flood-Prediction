"""Verification metrics for rainfall and inundation forecasts."""
from __future__ import annotations

import numpy as np


def rmse(pred, obs) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(obs)) ** 2)))


def categorical(pred, obs, thr: float) -> dict:
    """POD, FAR, CSI for exceeding `thr`."""
    p, o = np.asarray(pred) >= thr, np.asarray(obs) >= thr
    hits, miss, fa = (p & o).sum(), (~p & o).sum(), (p & ~o).sum()
    pod = hits / max(hits + miss, 1)
    far = fa / max(hits + fa, 1)
    csi = hits / max(hits + miss + fa, 1)
    return dict(pod=float(pod), far=float(far), csi=float(csi))


def iou(pred_depth, obs_depth, thr: float = 0.1) -> float:
    p, o = np.asarray(pred_depth) >= thr, np.asarray(obs_depth) >= thr
    union = (p | o).sum()
    return float((p & o).sum() / union) if union else 1.0
