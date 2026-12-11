import numpy as np
import pytest

from rainflood.config import load_config
from rainflood.data.features import FUT_CH, HIST_CH, INUN_CH, build_sample, inundation_features
from rainflood.data.scenes import PER_SCENE
from rainflood.data.synthetic import generate_dataset
from rainflood.fusion.fusion import bias_correct, idw_interpolate, radar_dbz_to_rain
from rainflood.models import baseline
from rainflood.warning.early_warning import alert_grid, overall, zone_alerts


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["synthetic"]["n_scenes"] = 4
    return c


@pytest.fixture(scope="module")
def scene(cfg):
    d = generate_dataset(cfg)
    return dict({k: d[k][0] for k in PER_SCENE}, static=d["static"])


def test_zr_conversion():
    assert radar_dbz_to_rain(np.array([5.0]))[0] == 0          # below noise floor
    r = radar_dbz_to_rain(np.array([40.0]))[0]
    assert 10 < r < 14                                          # ~11.5 mm/h at 40 dBZ


def test_idw_exact_at_gauge():
    idx = np.array([[2, 2], [7, 7]])
    f = idw_interpolate(idx, np.array([5.0, 20.0]), (10, 10))
    assert abs(f[2, 2] - 5.0) < 1e-2 and abs(f[7, 7] - 20.0) < 1e-2


def test_bias_correct_scales_field():
    idx = np.array([[0, 0], [1, 1], [2, 2]])
    out = bias_correct(np.full((4, 4), 5.0), idx, np.array([10.0, 10.0, 10.0]))
    assert np.allclose(out, 10.0)


def test_sample_shapes(cfg, scene):
    s = build_sample(scene, cfg)
    Th, Tf = cfg["time"]["history_steps"], cfg["time"]["forecast_steps"]
    n = cfg["domain"]["grid_size"]
    assert s["x_hist"].shape == (Th, HIST_CH, n, n)
    assert s["x_fut"].shape == (Tf, FUT_CH, n, n)
    f = inundation_features(s["past_accum"], s["y_rain"], s["static"], 0.5)
    assert f.shape == (INUN_CH, n, n) and np.isfinite(f).all()


def test_baseline_and_alerts(cfg, scene):
    s = build_sample(scene, cfg)
    rain = baseline.blend(s["fused_seq"], s["nwp_future"])
    assert rain.shape == s["y_rain"].shape and (rain >= 0).all()
    depth = baseline.rule_flood(s["past_accum"] + rain.sum(0) * 0.5, s["static"])
    zones = zone_alerts(rain, depth, cfg)
    assert len(zones) == cfg["alerts"]["zones_per_side"] ** 2
    assert overall(zones)["level"] == max(z["level"] for z in zones)


def test_alert_thresholds(cfg):
    rain = np.zeros((6, 8, 8)); rain[2, 3, 3] = 40.0
    g = alert_grid(rain, np.zeros((8, 8)), cfg)
    assert g["level"][3, 3] == 3 and g["level"][0, 0] == 0


def test_network_shapes(cfg):
    try:
        import torch
    except Exception:  # torch missing/broken in this environment
        pytest.skip("torch unavailable")
    from rainflood.models.networks import InundationUNet, RainfallNet
    n = cfg["domain"]["grid_size"]
    y = RainfallNet(HIST_CH, FUT_CH)(torch.randn(2, 6, HIST_CH, n, n), torch.randn(2, 6, FUT_CH, n, n))
    assert y.shape == (2, 6, n, n) and (y >= 0).all()
    d = InundationUNet(INUN_CH, 8).eval()(torch.randn(2, INUN_CH, n, n))
    assert d.shape == (2, n, n)
