"""Multi-source precipitation fusion: radar + satellite + rain gauges."""
from __future__ import annotations

import numpy as np


def radar_dbz_to_rain(dbz: np.ndarray, a: float = 200.0, b: float = 1.6,
                      min_dbz: float = 10.0, max_dbz: float = 55.0) -> np.ndarray:
    """Z-R conversion (Marshall-Palmer by default) with hail cap and noise floor. mm/h."""
    dbz = np.minimum(dbz, max_dbz)
    rain = ((10.0 ** (dbz / 10.0)) / a) ** (1.0 / b)
    return np.where(dbz >= min_dbz, rain, 0.0).astype(np.float32)


def idw_interpolate(idx: np.ndarray, values: np.ndarray, shape: tuple[int, int],
                    power: float = 2.0, eps: float = 1e-6) -> np.ndarray:
    """Inverse-distance-weighted interpolation of point gauges onto the grid."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    num = np.zeros(shape)
    den = np.zeros(shape)
    for (r, c), v in zip(idx, values):
        w = 1.0 / ((yy - r) ** 2 + (xx - c) ** 2 + eps) ** (power / 2)
        num += w * v
        den += w
    return (num / den).astype(np.float32)


def gauge_influence(idx: np.ndarray, shape: tuple[int, int], radius: float = 5.0) -> np.ndarray:
    """exp(-distance to nearest gauge / radius): 1 at a gauge, ->0 far away."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    dmin = np.full(shape, np.inf)
    for r, c in idx:
        dmin = np.minimum(dmin, np.hypot(yy - r, xx - c))
    return np.exp(-dmin / radius).astype(np.float32)


def bias_correct(field: np.ndarray, idx: np.ndarray, values: np.ndarray,
                 lo: float = 0.5, hi: float = 2.0) -> np.ndarray:
    """Mean-field bias adjustment of a gridded estimate against gauges (wet pixels only)."""
    f = field[idx[:, 0], idx[:, 1]]
    wet = (values > 0.5) & (f > 0.5)
    if wet.sum() < 3:
        return field
    ratio = float(np.clip(values[wet].sum() / f[wet].sum(), lo, hi))
    return field * ratio


def fuse_precip(sat: np.ndarray, radar_rain: np.ndarray, gauge_idx: np.ndarray,
                gauge_obs: np.ndarray, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    """Weighted merge of bias-corrected radar and satellite with gauge analysis.

    Returns (fused_rain, gauge_idw_field), both mm/h.
    """
    shape = sat.shape
    sat_bc = bias_correct(sat, gauge_idx, gauge_obs)
    rad_bc = bias_correct(radar_rain, gauge_idx, gauge_obs)
    g_field = idw_interpolate(gauge_idx, gauge_obs, shape)
    w_g = weights["gauge"] * gauge_influence(gauge_idx, shape)
    w_r, w_s = weights["radar"], weights["satellite"]
    fused = (w_r * rad_bc + w_s * sat_bc + w_g * g_field) / (w_r + w_s + w_g)
    return fused.astype(np.float32), g_field
