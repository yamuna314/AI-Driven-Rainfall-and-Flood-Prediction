"""Orchestration: scene -> fusion -> forecast engine -> inundation -> alerts."""
from __future__ import annotations

import numpy as np

from ..config import bounds, load_config
from ..data.features import build_sample
from ..data.scenes import load_scenes
from ..evaluation.metrics import iou, rmse
from ..models import baseline
from ..models.inference import DeepEngine, deep_available
from ..warning.early_warning import alert_grid, overall, zone_alerts


def _r(a, n=2):
    return np.round(np.asarray(a, dtype=np.float64), n).tolist()


class ForecastService:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.scenes = {s["id"]: s for s in load_scenes(self.cfg)}
        self.deep = DeepEngine(self.cfg) if deep_available(self.cfg) else None

    @property
    def engines(self) -> list[str]:
        return ["baseline"] + (["deep"] if self.deep else [])

    def list_scenes(self) -> list[dict]:
        Th = self.cfg["time"]["history_steps"]
        return [dict(id=i, peak_mm_hr=round(float(s["truth"][Th:].max()), 1))
                for i, s in self.scenes.items()]

    def _predict(self, sample: dict, engine: str):
        dt = self.cfg["time"]["step_minutes"] / 60.0
        if engine == "deep" and self.deep:
            return self.deep.predict(sample)
        rain = baseline.blend(sample["fused_seq"], sample["nwp_future"])
        depth = baseline.rule_flood(sample["past_accum"] + rain.sum(0) * dt, sample["static"])
        return rain, depth

    def forecast(self, scene_id: str, engine: str = "auto") -> dict:
        if scene_id not in self.scenes:
            raise KeyError(scene_id)
        if engine == "auto":
            engine = "deep" if self.deep else "baseline"
        if engine not in self.engines:
            raise ValueError(f"engine '{engine}' unavailable; options: {self.engines}")
        cfg, scene = self.cfg, self.scenes[scene_id]
        step, Th = cfg["time"]["step_minutes"], cfg["time"]["history_steps"]
        sample = build_sample(scene, cfg)
        rain, depth = self._predict(sample, engine)
        grid = alert_grid(rain, depth, cfg)
        zones = zone_alerts(rain, depth, cfg)

        frames = [dict(lead_min=(t - (Th - 1)) * step, kind="observed", rain=_r(sample["fused_seq"][t], 1))
                  for t in range(Th)]
        frames += [dict(lead_min=(k + 1) * step, kind="forecast", rain=_r(rain[k], 1)) for k in range(len(rain))]
        return dict(
            scene_id=scene_id, engine=engine, step_minutes=step,
            bounds=bounds(cfg), grid=list(depth.shape), domain=cfg["domain"]["name"],
            frames=frames,
            inundation=dict(depth=_r(depth, 2)),
            alerts=dict(level_grid=grid["level"].tolist(), overall=overall(zones), zones=zones),
            verification=dict(  # available because demo scenes carry ground truth
                rain_rmse_mm_hr=round(rmse(rain, sample["y_rain"]), 2),
                flood_iou_0p1m=round(iou(depth, sample["y_flood"]), 3),
            ),
        )
