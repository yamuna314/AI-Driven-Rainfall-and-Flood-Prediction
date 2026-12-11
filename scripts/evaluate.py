"""Compare persistence, NWP, advection-blend baseline and (if available) the deep models on held-out scenes."""
import json

import numpy as np

from rainflood.config import load_config, resolve
from rainflood.data.features import build_sample
from rainflood.data.scenes import load_scenes
from rainflood.evaluation.metrics import categorical, iou, rmse
from rainflood.models import baseline
from rainflood.models.inference import DeepEngine, deep_available
from rainflood.training.common import split_indices


def main():
    cfg = load_config()
    dt = cfg["time"]["step_minutes"] / 60.0
    scenes = load_scenes(cfg)
    _, va = split_indices(len(scenes), cfg["training"]["val_fraction"], cfg["training"]["seed"])
    deep = DeepEngine(cfg) if deep_available(cfg) else None
    thr = cfg["alerts"]["intensity_mm_hr"]["yellow"]
    acc = {}
    for i in va:
        x = build_sample(scenes[i], cfg)
        tf = x["y_rain"].shape[0]
        preds = {
            "persistence": baseline.persistence(x["fused_seq"][-1], tf),
            "nwp_raw": x["nwp_future"],
            "advection_nwp_blend": baseline.blend(x["fused_seq"], x["nwp_future"]),
        }
        floods = {k: baseline.rule_flood(x["past_accum"] + v.sum(0) * dt, x["static"]) for k, v in preds.items()}
        if deep:
            preds["deep_convlstm"], floods["deep_convlstm"] = deep.predict(x)
        for k, p in preds.items():
            m = acc.setdefault(k, dict(rmse=[], csi=[], pod=[], far=[], flood_iou=[]))
            c = categorical(p, x["y_rain"], thr)
            m["rmse"].append(rmse(p, x["y_rain"]))
            m["csi"].append(c["csi"]); m["pod"].append(c["pod"]); m["far"].append(c["far"])
            m["flood_iou"].append(iou(floods[k], x["y_flood"]))
    out = {k: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for k, d in acc.items()}
    path = resolve(cfg, "metrics")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"{'method':22s}" + "".join(f"{m:>11s}" for m in next(iter(out.values()))))
    for k, d in out.items():
        print(f"{k:22s}" + "".join(f"{v:11.3f}" for v in d.values()))


if __name__ == "__main__":
    main()
