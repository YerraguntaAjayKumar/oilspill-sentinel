import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.services.drift_service import EARTH_RADIUS_M

COAST_SOURCE = "Natural Earth 1:50m coastline, v5.1.2"


@lru_cache(maxsize=1)
def _segments():
    source = Path(__file__).with_name("natural_earth_50m_coastline.geojson")
    features = json.loads(source.read_text(encoding="utf-8"))["features"]
    starts, ends = [], []
    for feature in features:
        shape = feature["geometry"]
        lines = [shape["coordinates"]] if shape["type"] == "LineString" else shape["coordinates"]
        for line in lines:
            starts.extend(line[:-1])
            ends.extend(line[1:])
    return np.asarray(starts), np.asarray(ends)


def coastal_proximity(points):
    """Nearest approximate shoreline distance per hourly step across windage runs."""
    starts, ends = _segments()
    if not points:
        return
    origin = np.asarray(points[0]["positions"][1])
    offsets = (starts[:, 0] - origin[0] + 180) % 360 - 180
    local = (np.abs(offsets) < 8) & (np.abs(starts[:, 1] - origin[1]) < 4)
    if not local.any():
        return
    starts, ends = starts[local], ends[local]
    scale = np.pi * EARTH_RADIUS_M / 180 / 1000 * np.array([np.cos(np.radians(origin[1])), 1])
    start = (starts - origin) * scale
    start[:, 0] = offsets[local] * scale[0]
    vectors = ends - starts
    vectors[:, 0] = (vectors[:, 0] + 180) % 360 - 180
    vectors *= scale
    length_squared = np.sum(vectors ** 2, axis=1)
    for point in points:
        positions = (np.asarray(point["positions"]) - origin) * scale
        offsets_to_segment = positions[:, None, :] - start
        projection = np.sum(offsets_to_segment * vectors, axis=2)
        fraction = np.clip(np.divide(projection, length_squared, out=np.zeros_like(projection), where=length_squared > 0), 0, 1)
        nearest = start + fraction[:, :, None] * vectors
        distances = np.linalg.norm(positions[:, None, :] - nearest, axis=2)
        scenario, segment = np.unravel_index(distances.argmin(), distances.shape)
        lon, lat = origin + nearest[scenario, segment] / scale
        point["coast"] = {
            "distance_km": round(float(distances[scenario, segment]), 2),
            "central_distance_km": round(float(distances[1].min()), 2),
            "position": [float((lon + 180) % 360 - 180), float(lat)],
        }
