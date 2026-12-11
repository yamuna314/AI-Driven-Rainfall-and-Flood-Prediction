# GitHub upload plan (module by module)

Create the repo, then push one commit (or PR) per module so the history reads like a real project.
Each step leaves the repo in a working state.

| # | Commit message | Files |
|---|---|---|
| 1 | `chore: project scaffold and config` | `README.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `config/`, `src/rainflood/__init__.py`, `src/rainflood/config.py` |
| 2 | `feat(data): synthetic scene generator and provider interfaces` | `src/rainflood/data/synthetic.py`, `scenes.py`, `sources.py`, `__init__.py`, `scripts/generate_data.py` |
| 3 | `feat(fusion): radar, satellite and gauge fusion` | `src/rainflood/fusion/`, `src/rainflood/data/features.py` |
| 4 | `feat(models): baselines (persistence, advection, NWP blend)` | `src/rainflood/models/baseline.py`, `models/__init__.py` |
| 5 | `feat(warning): alert thresholds and zone aggregation` | `src/rainflood/warning/` |
| 6 | `feat(evaluation): verification metrics` | `src/rainflood/evaluation/` |
| 7 | `feat(models): ConvLSTM rainfall and U-Net inundation networks` | `src/rainflood/models/networks.py`, `inference.py` |
| 8 | `feat(training): training pipelines` | `src/rainflood/training/`, `scripts/train_all.py`, `scripts/evaluate.py` |
| 9 | `feat(api): FastAPI service` | `src/rainflood/api/` |
| 10 | `feat(frontend): operations dashboard` | `frontend/` |
| 11 | `test: unit and API tests` | `tests/` |
| 12 | `ci: Docker, Makefile, GitHub Actions, docs` | `Dockerfile`, `Makefile`, `.github/`, `docs/` |

```bash
git init && git branch -M main
git add README.md pyproject.toml requirements.txt .gitignore config src/rainflood/__init__.py src/rainflood/config.py
git commit -m "chore: project scaffold and config"
# ...repeat per row...
git remote add origin https://github.com/<you>/rainflood-ews.git && git push -u origin main
```
