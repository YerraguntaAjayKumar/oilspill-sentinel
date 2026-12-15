import asyncio
import logging
from datetime import datetime, timedelta, timezone
from math import asin, atan2, cos, degrees, isfinite, radians, sin, hypot, sqrt

import httpx
from pymongo import ReturnDocument

from app.database.connection import db
from app.services.coastal_proximity import COAST_SOURCE, coastal_proximity
from app.services.drift_service import EARTH_RADIUS_M

logger = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
WIND = ("wind_speed_10m", "wind_direction_10m")
MARINE = ("ocean_current_velocity", "ocean_current_direction", "wave_height", "sea_surface_temperature", "wave_direction")
WINDAGES = (0.01, 0.03, 0.05)
WIND_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"


def _environment(hour, wind, marine):
    return {
        **dict.fromkeys(WIND + MARINE),
        **dict(zip(WIND, wind.get(hour, ()))),
        **dict(zip(MARINE, marine.get(hour, ()))),
    }


def _rows(payload, fields):
    hourly = payload["hourly"]
    units = payload["hourly_units"]
    speed = fields[0]
    if units[speed] not in {"m/s", "km/h"}:
        raise ValueError("Environmental provider returned an unsupported velocity unit.")
    scale = 1 / 3.6 if units[speed] == "km/h" else 1
    rows = {}
    for index, time in enumerate(hourly["time"]):
        values = [hourly[field][index] for field in fields]
        values = [value if isinstance(value, (int, float)) and isfinite(value) else None for value in values]
        if values[0] is not None:
            values[0] *= scale
        rows[datetime.fromtimestamp(time, timezone.utc)] = values
    return rows


def _position(origin, east, north):
    longitude, latitude = map(radians, origin)
    angle = hypot(east, north) / EARTH_RADIUS_M
    bearing = atan2(east, north)
    target_lat = asin(max(-1, min(1, sin(latitude) * cos(angle) + cos(latitude) * sin(angle) * cos(bearing))))
    target_lon = longitude + atan2(
        sin(bearing) * sin(angle) * cos(latitude),
        cos(angle) - sin(latitude) * sin(target_lat),
    )
    # Keep the track on the same world copy when crossing the date line.
    return [degrees(target_lon), degrees(target_lat)]


def displacement_km(origin, target):
    first, last = radians(origin[1]), radians(target[1])
    half_lon = radians(target[0] - origin[0]) / 2
    chord = sin((last - first) / 2) ** 2 + cos(first) * cos(last) * sin(half_lon) ** 2
    return 2 * EARTH_RADIUS_M / 1000 * asin(sqrt(min(1, max(0, chord))))


def position_at(points, target):
    for index, point in enumerate(points):
        following = datetime.fromisoformat(point["at"])
        if target == following:
            return point
        if target < following and index:
            previous = points[index - 1]
            start = datetime.fromisoformat(previous["at"])
            portion = (target - start) / (following - start)
            positions = [[a + (b - a) * portion for a, b in zip(before, after)]
                         for before, after in zip(previous["positions"], point["positions"])]
            return {
                "at": target.isoformat(), "positions": positions,
                "displacement_km": displacement_km(points[0]["positions"][1], positions[1]),
                "environment_at": previous.get("environment_at"),
                "environment": previous.get("environment"),
            }
        if target < following:
            break
    return None


def integrate(origin, observed, end, wind, marine):
    """Advect windage scenarios with time-interpolated vectors at the source grid cells."""
    positions = [origin] * len(WINDAGES)
    points = [{"at": observed.isoformat(), "positions": positions}]

    def velocity(sample_hour):
        wind_speed, wind_from = wind.get(sample_hour, [None, None])
        current_speed, current_to, *_ = marine.get(sample_hour, [None] * len(MARINE))
        if None in (wind_speed, wind_from, current_speed, current_to):
            return None
        w, c = map(radians, (wind_from + 180, current_to))
        return current_speed * sin(c), current_speed * cos(c), wind_speed * sin(w), wind_speed * cos(w)

    cursor = observed
    while cursor < end:
        hour = cursor.replace(minute=0, second=0, microsecond=0)
        first = velocity(hour)
        if first is None:
            break
        following = min(hour + HOUR, end)
        seconds = (following - cursor).total_seconds()
        mid_fraction = ((cursor - hour).total_seconds() + seconds / 2) / HOUR.total_seconds()
        last = velocity(hour + HOUR) or first
        current_e, current_n, wind_e, wind_n = (a + (b - a) * mid_fraction for a, b in zip(first, last))
        positions = [
            _position(position, seconds * (current_e + windage * wind_e), seconds * (current_n + windage * wind_n))
            for position, windage in zip(positions, WINDAGES)
        ]
        cursor = following
        points.append({"at": cursor.isoformat(), "positions": positions})
    return points


async def fetch_forecast(case, now):
    observed = datetime.fromisoformat(case["observed_at"])
    longitude, latitude = case["centroid"]
    params = {
        "latitude": latitude, "longitude": longitude, "cell_selection": "sea",
        "timezone": "GMT", "timeformat": "unixtime", "wind_speed_unit": "ms",
        "past_days": 3, "forecast_days": 4,
    }
    async with httpx.AsyncClient(timeout=12) as client:
        wind_response, marine_response = await asyncio.gather(
            client.get(WIND_URL, params={**params, "hourly": ",".join(WIND)}),
            client.get(MARINE_URL, params={**params, "hourly": ",".join(MARINE)}),
        )
    wind_response.raise_for_status()
    marine_response.raise_for_status()
    wind_payload, marine_payload = wind_response.json(), marine_response.json()
    wind = _rows(wind_payload, WIND)
    marine = _rows(marine_payload, MARINE)
    end = observed + 72 * HOUR
    points = integrate(case["centroid"], observed, end, wind, marine) if end >= now else []
    hour = now.replace(minute=0, second=0, microsecond=0)
    for point in points:
        sample_time = datetime.fromisoformat(point["at"]).replace(minute=0, second=0, microsecond=0)
        point["environment_at"] = sample_time.isoformat()
        point["environment"] = _environment(sample_time, wind, marine)
        point["displacement_km"] = displacement_km(case["centroid"], point["positions"][1])
    try:
        await asyncio.to_thread(coastal_proximity, points)
    except (OSError, ValueError, KeyError):
        logger.warning("Coastline screening unavailable", exc_info=True)
    alert = None
    if end < now:
        alert = "The last satellite observation is outside the 72-hour drift window."
    elif len(points) < 2 or datetime.fromisoformat(points[-1]["at"]) < end:
        alert = "Wind or current coverage is incomplete. Estimates stop at the first missing interval."
    return {
        "source": "Open-Meteo Weather and Marine",
        "fetched_at": now.isoformat(),
        "observed_at": observed.isoformat(),
        "status": "available" if len(points) >= 2 else "unavailable",
        "estimated_now": position_at(points, now) if len(points) >= 2 else None,
        "environment_at": hour.isoformat(),
        "environment": _environment(hour, wind, marine),
        "sources": [
            {"endpoint": WIND_URL, "variables": WIND, "type": "Hourly atmospheric model output"},
            {"endpoint": MARINE_URL, "variables": MARINE, "type": "Hourly ocean and wave model output"},
        ],
        "coast_source": COAST_SOURCE,
        "windage_fractions": WINDAGES,
        "wind_grid": [wind_payload["longitude"], wind_payload["latitude"]],
        "marine_grid": [marine_payload["longitude"], marine_payload["latitude"]],
        "points": points if len(points) >= 2 else [],
        "alert": alert,
    }


async def refresh_tracking():
    """Claim due cases through MongoDB so requests and server workers share a schedule."""
    while True:
        database = db.get_db()
        if database is not None:
            try:
                await _refresh_due(database["spill_tracks"])
            except Exception:
                logger.exception("Spill tracking refresh failed")
        await asyncio.sleep(30)


async def _refresh_due(collection):
    for _ in range(3):
        now = datetime.now(timezone.utc)
        case = await collection.find_one_and_update(
            {"$or": [{"next_refresh_at": {"$exists": False}}, {"next_refresh_at": {"$lte": now.isoformat()}}]},
            {"$set": {"next_refresh_at": (now + timedelta(minutes=15)).isoformat()}},
            sort=[("next_refresh_at", 1)],
            return_document=ReturnDocument.AFTER,
        )
        if case is None:
            return
        try:
            forecast = await fetch_forecast(case, now)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
            logger.warning("Environmental refresh failed for %s: %s", case["track_id"], exc)
            updates = {"refresh_error": "Environmental provider unavailable. Any displayed forecast is from the last successful refresh."}
        else:
            updates = {
                "forecast": forecast,
                "refresh_error": None,
                "next_refresh_at": (now + HOUR).isoformat(),
            }
        await collection.update_one({"_id": case["_id"]}, {"$set": updates})
