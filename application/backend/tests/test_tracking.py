import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.transform import from_origin
from unittest.mock import AsyncMock

from app.api import tracking
from app.main import app
from app.schemas.common import APIResponse
from app.services.tracking_service import acquisition_metadata, candidate_boundary


def test_candidate_boundary_uses_source_grid_and_selected_component(tmp_path):
    image = tmp_path / "scene.tif"
    mask = tmp_path / "mask.png"
    pixels = np.zeros((8, 8), dtype=np.uint8)
    pixels[1:3, 1:4] = 255
    pixels[5:7, 5:7] = 255
    Image.fromarray(pixels).save(mask)
    with rasterio.open(
        image, "w", driver="GTiff", width=8, height=8, count=1,
        dtype="uint8", crs="EPSG:4326", transform=from_origin(80, 15, 0.001, 0.001),
    ) as dataset:
        dataset.write(pixels, 1)

    result = candidate_boundary(
        image, mask, {"region_id": 1, "area_pixels": 6, "centroid": [2, 1.5]}, "deep_sar_png_v1"
    )

    assert result["centroid"] == pytest.approx([80.0025, 14.998])
    assert result["area_km2"] == pytest.approx(0.0714, abs=0.0005)
    ring = result["boundary"]["coordinates"][0]
    assert min(point[0] for point in ring) == pytest.approx(80.001)
    assert max(point[0] for point in ring) == pytest.approx(80.004)

    with pytest.raises(ValueError, match="does not match"):
        candidate_boundary(
            image, mask, {"region_id": 2, "area_pixels": 6, "centroid": [2, 1.5]}, "deep_sar_png_v1"
        )


def test_acquisition_requires_an_explicit_zoned_metadata_timestamp():
    assert acquisition_metadata({"ACQUISITION_TIME": "2018-12-07", "TIFFTAG_DATETIME": "2018:12:07 12:30:00"}) == {}
    assert acquisition_metadata({"SENSING_START": "2018-12-07T12:30:00Z"})["acquisition_at"] == "2018-12-07T12:30:00+00:00"


@pytest.mark.parametrize("target", ["2018-12-06T00:00:00Z", "2018-12-07T00:00:00Z", "2018-12-10T00:01:00Z"])
def test_forecast_rejects_dates_outside_observation_window(monkeypatch, target):
    monkeypatch.setattr(tracking, "get_track", AsyncMock(return_value=APIResponse(
        success=True, data={"observed_at": "2018-12-07T00:00:00Z"},
    )))
    fetch = AsyncMock()
    monkeypatch.setattr(tracking, "fetch_forecast", fetch)
    with TestClient(app) as client:
        response = client.get("/api/v1/tracking/test/forecast", params={"target_at": target})
    assert response.status_code == 422
    fetch.assert_not_called()
