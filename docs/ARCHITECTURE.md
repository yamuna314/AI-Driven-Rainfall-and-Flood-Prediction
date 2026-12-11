# Architecture notes

## Data flow
1. **Ingest** (`data/`): four providers return arrays on one grid (`domain.grid_size`, default 48x48) at 30-min steps.
2. **Fuse** (`fusion/fusion.py`): radar dBZ -> rain (Z=200R^1.6, 10-55 dBZ), radar and satellite are mean-field
   bias-corrected against gauges, gauges are interpolated by IDW, then merged with weights
   `radar : satellite : gauge*exp(-d/5)`.
3. **Forecast** (`models/networks.py::RainfallNet`): 6 history steps -> 6 forecast steps.
4. **Inundation** (`models/networks.py::InundationUNet`): accumulations + terrain -> depth.
5. **Warn** (`warning/early_warning.py`): per-cell level = max(intensity level, 3 h accumulation level, flood-depth level);
   aggregated to zones with lead time to peak.
6. **Serve** (`api/`): FastAPI JSON; `frontend/` renders overlays on a Leaflet map.

## Design decisions
* Torch is optional at runtime: baselines + API work without it, deep engine auto-enables when checkpoints exist.
* Training the flood model on true forecast rainfall (teacher forcing) keeps it independent of rainfall-model errors; noise augmentation narrows the train/inference gap.
* Heavy-rain weighted loss counters the class imbalance of extreme events.

## Known limitations
* Synthetic labels: reported scores are not real skill. Real flood labels are the single biggest upgrade.
* 3 h horizon, ~1.5 km cells (domain/grid dependent); no probabilistic output yet (extension: ensemble / quantile heads).
* Global motion baseline only; the ConvLSTM learns local advection and growth/decay.
* Zones are a regular grid until admin polygons are supplied.

## Extension ideas
Probabilistic forecasts (ensembles, CRPS loss), attention/Transformer nowcasters, hydrodynamic coupling,
SMS/WhatsApp/CAP alert dissemination, drain/pump asset overlay, scheduled ingestion with Airflow/cron.
