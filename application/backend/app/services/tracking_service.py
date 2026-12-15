from datetime import datetime, timezone
from math import fsum

import numpy as np
import rasterio
from PIL import Image
from rasterio.features import shapes
from rasterio.warp import transform_geom

from app.ml.features.geometry import _label_components


def acquisition_metadata(tags):
    for key in ("SENSING_START", "ACQUISITION_DATETIME", "ACQUISITION_TIME"):
        try:
            timestamp = datetime.fromisoformat(tags.get(key, "").replace("Z", "+00:00"))
        except ValueError:
            continue
        if timestamp.utcoffset() is not None and timestamp <= datetime.now(timezone.utc):
            return {"acquisition_at": timestamp.astimezone(timezone.utc).isoformat(), "acquisition_source": key}
    return {}


def candidate_boundary(image_path, mask_path, region, profile_id):
    with rasterio.open(image_path) as raster, Image.open(mask_path) as mask_image:
        if raster.crs is None or raster.transform.is_identity:
            raise ValueError("Tracking requires a GeoTIFF with a valid CRS and affine transform.")
        if profile_id != "deep_sar_png_v1" or raster.count != 1 or raster.dtypes[0] != "uint8":
            raise ValueError(
                "Tracking currently requires a single-band, 8-bit GeoTIFF prepared for the Deep-SAR profile."
            )
        if mask_image.size != (raster.width, raster.height):
            raise ValueError("The segmentation mask does not align with the source raster.")
        labels, _ = _label_components(np.asarray(mask_image.convert("L")) > 0)
        selected = labels == region["region_id"]
        if int(selected.sum()) != region["area_pixels"]:
            raise ValueError("The saved candidate does not match the current mask. Run analysis again.")
        if np.any(selected & (raster.dataset_mask() == 0)):
            raise ValueError("This candidate includes pixels outside the valid raster footprint.")
        geometry, _ = next(shapes(selected.astype("uint8"), mask=selected, transform=raster.transform))
        geographic = transform_geom(raster.crs, "EPSG:4326", geometry)
        equal_area = transform_geom("EPSG:4326", "EPSG:6933", geographic)
        x, y = region["centroid"]
        centroid = transform_geom(raster.crs, "EPSG:4326", {
            "type": "Point", "coordinates": raster.transform * (x + 0.5, y + 0.5),
        })
        return {
            **acquisition_metadata(raster.tags()),
            "boundary": geographic,
            "centroid": centroid["coordinates"],
            "area_km2": _area(equal_area) / 1_000_000,
            "source_crs": str(raster.crs),
            "source_transform": list(raster.transform)[:6],
        }


def _area(geometry):
    def ring_area(ring):
        return abs(fsum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))) / 2

    polygons = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [polygons]
    return fsum(ring_area(outer) - fsum(map(ring_area, holes)) for outer, *holes in polygons)
