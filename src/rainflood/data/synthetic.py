"""Synthetic multi-source scene generator.

Produces physically-motivated stand-ins for the four data streams the system
fuses (satellite, radar, rain gauges, NWP) plus a flood-depth label, so the
whole pipeline can be developed, tested and demonstrated without data access.
Replace with real loaders (see sources.py) for production use.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift, uniform_filter

STATIC_CHANNELS = ["elevation", "slope", "depression", "imperviousness"]


def make_static(size: int, seed: int = 0) -> np.ndarray:
    """Static terrain/land-surface fields, shape (4, H, W), all scaled to ~[0, 1].

    Domain layout: high ground in the west, coast in the east, a river valley
    crossing the domain and an urban (impervious) core near the coast.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    noise = gaussian_filter(rng.standard_normal((size, size)), size / 10)
    noise /= np.abs(noise).max()
    dem = 45 * (1 - xx) ** 1.5 + 6 * noise + 3 * yy
    river = np.exp(-((yy - (0.55 + 0.1 * np.sin(6 * xx))) ** 2) / (2 * 0.03**2))
    dem = np.clip(dem - 5 * river, 0.5, None)
    dem_n = (dem - dem.min()) / (dem.max() - dem.min())
    gy, gx = np.gradient(dem)
    slope = np.hypot(gy, gx)
    slope_n = slope / slope.max()
    tpi = uniform_filter(dem, size=max(5, size // 6)) - dem  # >0 => local depression
    depress = np.clip(tpi, 0, None)
    depress = depress / max(depress.max(), 1e-6)
    imperv = 0.8 * np.exp(-(((xx - 0.75) ** 2 + (yy - 0.5) ** 2)) / (2 * 0.18**2)) + 0.1
    imperv = np.clip(imperv + 0.05 * noise, 0.05, 0.95)
    return np.stack([dem_n, slope_n, depress, imperv]).astype(np.float32)


def _truth_rain(T: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Moving convective cells with a life-cycle envelope. Units: mm/h."""
    yy, xx = np.mgrid[0:size, 0:size]
    rain = np.zeros((T, size, size), np.float32)
    for _ in range(int(rng.integers(1, 4))):
        y0, x0 = rng.uniform(0.15, 0.85, 2) * size
        vy, vx = rng.uniform(-0.6, 0.6), rng.uniform(0.2, 0.8)  # drifts toward coast
        sig = rng.uniform(0.07, 0.15) * size
        peak = rng.uniform(15, 90)
        t_peak, life = rng.uniform(0.3, 0.8) * T, rng.uniform(3, 6)
        for t in range(T):
            env = np.exp(-((t - t_peak) ** 2) / (2 * life**2))
            cy, cx = y0 + vy * t, x0 + vx * t
            rain[t] += peak * env * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig**2))
    tex = gaussian_filter(rng.standard_normal((T, size, size)), (0, 1.5, 1.5))
    tex /= tex.std() + 1e-9
    rain *= np.clip(1 + 0.25 * tex, 0.3, None)
    rain[rain < 0.05] = 0
    return rain.astype(np.float32)


def rain_to_dbz(rain: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Marshall-Palmer Z = 200 R^1.6 with measurement noise."""
    z = 200.0 * np.maximum(rain, 0) ** 1.6
    dbz = 10 * np.log10(np.maximum(z, 1e-2))
    dbz = dbz + rng.normal(0, 1.5, rain.shape) * (rain > 0.1)
    return dbz.astype(np.float32)


def flood_depth(accum_mm: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Simple runoff + ponding rule used to create synthetic flood labels (metres)."""
    dem, _, depress, imperv = static
    runoff = accum_mm * (0.25 + 0.65 * imperv)
    excess = np.maximum(runoff - 15.0, 0.0)  # storm-drain capacity
    depth = gaussian_filter(excess, 2.0) * (0.001 + 0.006 * depress + 0.003 * (1 - dem))
    return np.clip(depth, 0, 3.0).astype(np.float32)


def make_scene(static: np.ndarray, cfg: dict, rng: np.random.Generator) -> dict:
    size = static.shape[-1]
    Th, Tf = cfg["time"]["history_steps"], cfg["time"]["forecast_steps"]
    T, dt = Th + Tf, cfg["time"]["step_minutes"] / 60.0
    G = cfg["synthetic"]["n_gauges"]

    truth = _truth_rain(T, size, rng)
    sat = gaussian_filter(truth, (0, 2, 2)) * 0.85 * rng.lognormal(0, 0.3, truth.shape)
    radar_dbz = rain_to_dbz(truth, rng)

    cells = rng.choice(size * size, G, replace=False)
    gidx = np.stack([cells // size, cells % size], 1).astype(np.int32)
    gobs = truth[:, gidx[:, 0], gidx[:, 1]] * (1 + 0.05 * rng.standard_normal((T, G)))
    gobs = np.maximum(gobs, 0)

    dy, dx = rng.integers(-3, 4, 2)  # NWP displacement error (cells)
    nwp = nd_shift(truth, (0, dy, dx), order=1, mode="constant")
    nwp = gaussian_filter(nwp, (0, 1.5, 1.5)) * rng.uniform(0.6, 1.5)
    nwp_rh = np.clip(0.55 + 0.4 * np.tanh(nwp / 10) + rng.normal(0, 0.02, nwp.shape), 0, 1)

    accum = truth.sum(0) * dt
    return dict(
        truth=truth, sat=sat.astype(np.float32), radar_dbz=radar_dbz,
        nwp=nwp.astype(np.float32), nwp_rh=nwp_rh.astype(np.float32),
        gauge_idx=gidx, gauge_obs=gobs.astype(np.float32),
        flood=flood_depth(accum, static),
    )


def generate_dataset(cfg: dict) -> dict:
    """Return stacked arrays ready for np.savez_compressed."""
    size = cfg["domain"]["grid_size"]
    rng = np.random.default_rng(cfg["synthetic"]["seed"])
    static = make_static(size, cfg["synthetic"]["seed"])
    scenes = [make_scene(static, cfg, rng) for _ in range(cfg["synthetic"]["n_scenes"])]
    out = {k: np.stack([s[k] for s in scenes]) for k in scenes[0]}
    out["static"] = static
    return out
