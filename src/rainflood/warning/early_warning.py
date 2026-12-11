"""Alert generation from forecast rainfall + predicted inundation."""
from __future__ import annotations

import numpy as np

LEVELS = ["Green", "Yellow", "Orange", "Red"]


def _classify(value: np.ndarray, thr: dict) -> np.ndarray:
    lvl = np.zeros(np.shape(value), np.int8)
    lvl = np.where(value >= thr["yellow"], 1, lvl)
    lvl = np.where(value >= thr["orange"], 2, lvl)
    lvl = np.where(value >= thr["red"], 3, lvl)
    return lvl.astype(np.int8)


def alert_grid(rain: np.ndarray, depth: np.ndarray, cfg: dict) -> dict:
    """rain: (Tf,H,W) mm/h forecast; depth: (H,W) m. Returns per-cell fields and level map."""
    dt = cfg["time"]["step_minutes"] / 60.0
    a = cfg["alerts"]
    max_int = rain.max(0)
    accum = rain.sum(0) * dt
    lv_int = _classify(max_int, a["intensity_mm_hr"])
    lv_acc = _classify(accum, a["accum_3h_mm"])
    lv_fld = _classify(depth, a["flood_depth_m"])
    level = np.maximum(np.maximum(lv_int, lv_acc), lv_fld)
    return dict(level=level, max_intensity=max_int, accum=accum,
                peak_step=rain.argmax(0), driver_flood=lv_fld, driver_rain=np.maximum(lv_int, lv_acc))


def zone_alerts(rain: np.ndarray, depth: np.ndarray, cfg: dict) -> list[dict]:
    """Aggregate to a regular zone grid (replace with admin boundaries/GeoJSON in production)."""
    g = alert_grid(rain, depth, cfg)
    n = cfg["alerts"]["zones_per_side"]
    H, W = depth.shape
    hs, ws = H // n, W // n
    step_min = cfg["time"]["step_minutes"]
    zones = []
    for i in range(n):
        for j in range(n):
            sl = (slice(i * hs, (i + 1) * hs), slice(j * ws, (j + 1) * ws))
            lvl = int(g["level"][sl].max())
            r = rain[(slice(None),) + sl]
            peak_t = int(np.unravel_index(r.argmax(), r.shape)[0])
            zones.append(dict(
                zone=f"Z{i * n + j + 1:02d}", row=i, col=j, level=lvl, level_name=LEVELS[lvl],
                max_intensity_mm_hr=round(float(g["max_intensity"][sl].max()), 1),
                accum_mm=round(float(g["accum"][sl].max()), 1),
                max_depth_m=round(float(depth[sl].max()), 2),
                flooded_area_pct=round(float((depth[sl] >= cfg["alerts"]["flood_depth_m"]["yellow"]).mean() * 100), 1),
                peak_lead_min=(peak_t + 1) * step_min,
                message=_message(lvl, float(g["max_intensity"][sl].max()), float(depth[sl].max()), (peak_t + 1) * step_min),
            ))
    return sorted(zones, key=lambda z: (-z["level"], -z["max_depth_m"]))


def _message(level: int, intensity: float, depth: float, lead: int) -> str:
    if level == 0:
        return "No significant rainfall or flooding expected."
    base = f"Peak rainfall about {intensity:.0f} mm/h expected in ~{lead} min"
    if depth >= 0.1:
        base += f"; localized inundation up to {depth:.1f} m possible"
    return base + ". " + {1: "Be aware.", 2: "Be prepared.", 3: "Take action."}[level]


def overall(zones: list[dict]) -> dict:
    top = max(z["level"] for z in zones)
    return dict(level=top, level_name=LEVELS[top],
                zones_at_or_above_orange=sum(z["level"] >= 2 for z in zones))
