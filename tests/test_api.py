import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from retail_forecast.api.app import create_app  # noqa: E402


@pytest.fixture()
def client(cfg, service, monkeypatch):
    monkeypatch.delenv("RF_API_KEY", raising=False)
    monkeypatch.setenv("RF_ALLOW_INSECURE_DEV", "true")
    with TestClient(create_app(cfg, service)) as c:
        yield c


def test_health(client):
    assert client.get("/health/live").json()["status"] == "ok"
    assert client.get("/health/ready").json()["status"] == "ready"


def test_forecast_post_and_get(client):
    r = client.post("/v1/forecast", json={"start_date": "2016-04-25", "horizon_days": 7})
    assert r.status_code == 200 and len(r.json()["forecasts"]) == 7
    assert r.headers["X-Request-ID"]
    g = client.get("/v1/forecast", params={"start_date": "2016-04-25", "horizon_days": 7})
    assert g.json()["total_forecast"] == r.json()["total_forecast"]


def test_validation_errors(client):
    assert client.post("/v1/forecast", json={"start_date": "2016-04-25", "horizon_days": 99}).status_code == 422
    assert client.post("/v1/forecast", json={"start_date": "2010-01-01"}).status_code == 422
    assert client.post("/v1/forecast", json={"start_date": "2016-04-25", "bogus": 1}).status_code == 422


def test_inventory_recommendation(client):
    r = client.post("/v1/inventory/recommendation", json={"on_hand": 1000, "on_order": 0})
    body = r.json()
    assert r.status_code == 200 and body["recommended_order_units"] > 0 and body["protection_days"] == 3


def test_api_key_enforced(cfg, service, monkeypatch):
    monkeypatch.delenv("RF_ALLOW_INSECURE_DEV", raising=False)
    monkeypatch.setenv("RF_API_KEY", "s3cret")
    with TestClient(create_app(cfg, service)) as c:
        body = {"start_date": "2016-04-25"}
        assert c.post("/v1/forecast", json=body).status_code == 401
        assert c.post("/v1/forecast", json=body, headers={"X-API-Key": "nope"}).status_code == 401
        assert c.post("/v1/forecast", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health/live").status_code == 200   # probes stay open


def test_missing_api_key_fails_closed(cfg, service, monkeypatch):
    monkeypatch.delenv("RF_API_KEY", raising=False)
    monkeypatch.delenv("RF_ALLOW_INSECURE_DEV", raising=False)
    with TestClient(create_app(cfg, service)) as c:
        assert c.get("/health/live").status_code == 200
        assert c.post("/v1/forecast", json={"start_date": "2016-04-25"}).status_code == 503
