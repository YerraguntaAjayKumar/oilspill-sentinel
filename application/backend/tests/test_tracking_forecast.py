from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from app.services.tracking_forecast import _rows, integrate, WIND
from app.services import tracking_forecast
from app.services.coastal_proximity import coastal_proximity


def test_drift_uses_wind_from_current_toward_and_stops_at_gap():
    hour = datetime(2026, 11, 28, tzinfo=timezone.utc)
    start = hour + timedelta(minutes=30)
    wind = {hour: [10, 270], hour + timedelta(hours=2): [10, 270]}
    marine = {hour: [1, 90, 2, 29], hour + timedelta(hours=2): [1, 90, 2, 29]}

    points = integrate([179.99, 0], start, hour + timedelta(hours=3), wind, marine)

    assert len(points) == 2
    assert points[-1]["at"] == (hour + timedelta(hours=1)).isoformat()
    low, central, high = points[-1]["positions"]
    assert 180 < low[0] < central[0] < high[0]
    assert central == pytest.approx([180.011044, 0], abs=0.00001)


def test_provider_velocity_units_and_missing_values():
    payload = {
        "hourly_units": {"wind_speed_10m": "km/h"},
        "hourly": {"time": [0, 3600], "wind_speed_10m": [36, None], "wind_direction_10m": [270, None]},
    }
    rows = _rows(payload, WIND)
    assert list(rows.values()) == [[10, 270], [None, None]]


def test_midpoint_interpolation_does_not_wrap_directions_through_south():
    hour = datetime(2026, 11, 28, tzinfo=timezone.utc)
    following = hour + timedelta(hours=1)
    wind = {hour: [10, 350], following: [10, 10]}
    marine = {hour: [0, 0], following: [0, 0]}
    points = integrate([0, 0], hour, following, wind, marine)
    assert points[-1]["positions"][1][0] == pytest.approx(0)
    assert points[-1]["positions"][1][1] < 0
    midpoint = tracking_forecast.position_at(points, hour + timedelta(minutes=30))
    assert midpoint["displacement_km"] == pytest.approx(0.532, abs=0.005)
    assert tracking_forecast.position_at(points, following + timedelta(seconds=1)) is None


def test_coastal_proximity_uses_bundled_shoreline_geometry():
    points = [{"positions": [[-80.05, 25.8]] * 3}]
    coastal_proximity(points)
    coast = points[0]["coast"]
    assert 5 < coast["distance_km"] < 30
    assert coast["position"][0] < -80.05


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_failure", [False, True])
async def test_background_refresh_persists_forecast_or_preserves_last_good_one(monkeypatch, provider_failure):
    collection = AsyncMock()
    collection.find_one_and_update.side_effect = [{"_id": "track", "track_id": "track"}, None]
    forecast = {"points": [{"at": "2026-11-28T00:00:00Z"}]}
    provider = AsyncMock(return_value=forecast, side_effect=ValueError("missing data") if provider_failure else None)
    monkeypatch.setattr(tracking_forecast, "fetch_forecast", provider)

    await tracking_forecast._refresh_due(collection)

    query, operation = collection.update_one.await_args.args
    assert query == {"_id": "track"}
    updates = operation["$set"]
    if provider_failure:
        assert "forecast" not in updates
        assert updates["refresh_error"]
    else:
        assert updates["forecast"] == forecast
        assert updates["refresh_error"] is None
        assert "next_refresh_at" in updates
