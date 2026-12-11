import pytest
from fastapi.testclient import TestClient

from rainflood.api import main


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from rainflood.api.service import ForecastService
    from rainflood.config import load_config
    cfg = load_config()
    cfg["synthetic"]["n_scenes"] = 3
    cfg["paths"]["scenes"] = "data/test_scenes.npz"
    main.get_service.cache_clear()
    main.get_service = lambda svc=ForecastService(cfg): svc
    return TestClient(main.create_app())


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and "baseline" in r.json()["engines"]


def test_forecast_payload(client):
    sid = client.get("/api/scenes").json()[0]["id"]
    j = client.get(f"/api/forecast/{sid}").json()
    assert len(j["frames"]) == 12 and j["alerts"]["overall"]["level_name"] in {"Green", "Yellow", "Orange", "Red"}
    assert len(j["inundation"]["depth"]) == j["grid"][0]


def test_unknown_scene_and_engine(client):
    assert client.get("/api/forecast/nope").status_code == 404
    sid = client.get("/api/scenes").json()[0]["id"]
    assert client.get(f"/api/forecast/{sid}?engine=bogus").status_code == 422
