import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize(
    ("target", "longitude", "distance"),
    [
        ("2026-11-28T01:00:00Z", -179.98262, 3.6),
        ("2026-11-27T23:00:00Z", 179.95263, 3.6),
        ("2026-11-28T00:00:00Z", 179.985, 0.0),
    ],
)
def test_drift_estimate(target, longitude, distance):
    response = TestClient(app).post("/api/v1/drift/estimate", json={
        "latitude": 0,
        "longitude": 179.985,
        "observed_at": "2026-11-28T00:00:00Z",
        "target_at": target,
        "current_east": 0.7,
        "current_north": 0,
        "wind_east": 10,
        "wind_north": 0,
    })
    assert response.status_code == 200
    result = response.json()["data"]
    assert result["latitude"] == pytest.approx(0)
    assert result["longitude"] == pytest.approx(longitude, abs=0.00001)
    assert result["distance_km"] == pytest.approx(distance)


def test_drift_rejects_target_outside_horizon():
    response = TestClient(app).post("/api/v1/drift/estimate", json={
        "latitude": 0,
        "longitude": 0,
        "observed_at": "2026-11-24T00:00:00Z",
        "target_at": "2026-11-28T00:00:00Z",
        "current_east": 0,
        "current_north": 0,
        "wind_east": 0,
        "wind_north": 0,
    })
    assert response.status_code == 422
    assert "72 hours" in response.json()["detail"]
