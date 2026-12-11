
# AI/ML-Based Integrated Heavy Rainfall Early Warning and Inundation Prediction System

Fuses **satellite**, **Doppler radar**, **rain-gauge / AWS** and **NWP** data, forecasts rainfall for the
next 3 hours with a ConvLSTM, converts rainfall + terrain into a **flood-depth map** with a U-Net, and issues
zone-wise **Green / Yellow / Orange / Red** alerts through a REST API and a web dashboard.

```
 Satellite ─┐                                     ┌─► Rainfall forecast (ConvLSTM)
 Radar ─────┤  regrid → QC → bias-correct → fuse ─┤                                  ┌─► Alerts (zones)
 Gauges ────┤        (fusion/)                    └─► Inundation depth (U-Net) ──────┤
 NWP ───────┘                                                                       └─► Dashboard (frontend/)
```

## Quick start
```bash
pip install -r requirements.txt && pip install -e .
make data        # synthetic multi-source scenes -> data/scenes.npz
make train       # trains rainfall + inundation models -> models/*.pt   (CPU ok, a few minutes)
make evaluate    # baselines vs deep models -> outputs/metrics.json
make serve       # http://localhost:8000  (dashboard + API docs at /docs)
make test
```
The API works even before training (it falls back to an advection + NWP blend baseline and a rule-based
flood estimate); after `make train` the `deep` engine becomes available automatically.

## Repository layout (one module = one GitHub commit/PR, see docs/GITHUB_PLAN.md)
| Path | Purpose |
|---|---|
| `config/config.yaml` | Domain, grid, time steps, fusion weights, training and alert thresholds |
| `src/rainflood/data/` | Synthetic generator, scene I/O, feature builder, **provider stubs for real data** |
| `src/rainflood/fusion/` | Z-R conversion, IDW gauge analysis, bias correction, weighted fusion |
| `src/rainflood/models/` | ConvLSTM + U-Net (PyTorch), baselines, inference engine |
| `src/rainflood/training/` | Training loops with validation and checkpointing |
| `src/rainflood/warning/` | Threshold alert logic and zone aggregation |
| `src/rainflood/evaluation/` | RMSE, POD/FAR/CSI, flood IoU |
| `src/rainflood/api/` | FastAPI service (`/api/health`, `/api/scenes`, `/api/forecast/{id}`) |
| `frontend/` | Dashboard: map overlay, time slider, KPI cards, zone alert table |
| `scripts/`, `tests/`, `Dockerfile`, `.github/workflows/ci.yml` | Tooling |

## Models
* **RainfallNet** - ConvLSTM encoder-decoder. Encoder input per step (10 ch): fused rain, radar rain, satellite,
  gauge IDW, NWP rain, NWP humidity, + 4 static terrain fields. Decoder is driven by NWP guidance for each lead time.
  Output: rain rate for 6 x 30 min. Loss: log-space MSE weighted toward heavy rain.
* **InundationUNet** - input (7 ch): log past accumulation, log forecast accumulation, log forecast max intensity,
  elevation, slope, depression index, imperviousness. Output: depth in metres. Trained teacher-forced with
  noise augmentation, at inference it consumes the ConvLSTM forecast.

## Using real data (important)
Everything runs on **synthetic** scenes by default so the pipeline is reproducible. The metrics it prints are
*not* real-world skill. To go live, implement the adapters in `src/rainflood/data/sources.py`
(IMERG/INSAT, IMD DWR, AWS/ARG, NCUM/GFS), regrid to the model grid, and replace the synthetic flood labels with
observed/hydrodynamic-model inundation (e.g. Sentinel-1 flood maps, HEC-RAS/LISFLOOD-FP runs, field reports).
Replace the regular alert zones with administrative boundaries, and tune thresholds in `config.yaml`.

See `docs/ARCHITECTURE.md` for design notes and limitations


