from math import asin, atan2, cos, degrees, hypot, radians, sin

from app.schemas.drift import DriftRequest

EARTH_RADIUS_M = 6_371_008.8
MAX_HOURS = 72


def estimate_drift(request: DriftRequest) -> dict:
    hours = (request.target_at - request.observed_at).total_seconds() / 3600
    if abs(hours) > MAX_HOURS:
        raise ValueError(f"Choose a target within {MAX_HOURS} hours of the observation.")

    east = request.current_east + request.windage * request.wind_east
    north = request.current_north + request.windage * request.wind_north
    speed = hypot(east, north)
    if speed > 100:
        raise ValueError("Combined drift speed exceeds 100 m/s. Check the input units.")

    signed_distance = speed * hours * 3600
    angle = signed_distance / EARTH_RADIUS_M
    bearing = atan2(east, north)
    lat = radians(request.latitude)
    lon = radians(request.longitude)
    sin_lat = sin(lat) * cos(angle) + cos(lat) * sin(angle) * cos(bearing)
    target_lat = asin(max(-1.0, min(1.0, sin_lat)))
    target_lon = lon + atan2(
        sin(bearing) * sin(angle) * cos(lat),
        cos(angle) - sin(lat) * sin(target_lat),
    )
    return {
        "latitude": degrees(target_lat),
        "longitude": (degrees(target_lon) + 180) % 360 - 180,
        "target_at": request.target_at.isoformat(),
        "elapsed_hours": hours,
        "distance_km": abs(signed_distance) / 1000,
        "speed_mps": speed,
    }
