"""FastAPI application. Run: uvicorn rainflood.api.main:app --reload"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import ROOT
from .service import ForecastService


@lru_cache(maxsize=1)
def get_service() -> ForecastService:
    return ForecastService()


def create_app() -> FastAPI:
    app = FastAPI(title="Rainfall Early Warning & Inundation API", version=__version__)

    @app.get("/api/health")
    def health():
        svc = get_service()
        return {"status": "ok", "version": __version__, "engines": svc.engines, "scenes": len(svc.scenes)}

    @app.get("/api/scenes")
    def scenes():
        return get_service().list_scenes()

    @app.get("/api/forecast/{scene_id}")
    def forecast(scene_id: str, engine: str = Query("auto", pattern="^(auto|baseline|deep)$")):
        try:
            return get_service().forecast(scene_id, engine)
        except KeyError:
            raise HTTPException(404, f"unknown scene '{scene_id}'")
        except ValueError as e:
            raise HTTPException(400, str(e))

    web = Path(ROOT) / "frontend"
    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


app = create_app()
