import rasterio
import numpy as np
from pathlib import Path


# ============================================================
# 1. File paths
# ============================================================

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)


# ============================================================
# 2. Read image metadata
# ============================================================

with rasterio.open(image_path) as src:

    image = src.read(1)

    image_width = src.width
    image_height = src.height

    image_crs = src.crs
    image_transform = src.transform
    image_bounds = src.bounds

    pixel_width = abs(src.transform.a)
    pixel_height = abs(src.transform.e)


# ============================================================
# 3. Read mask
# ============================================================

with rasterio.open(mask_path) as src:

    mask = src.read(1)

    mask_crs = src.crs
    mask_transform = src.transform


# ============================================================
# 4. Create binary oil mask
# ============================================================

oil = mask > 0


# ============================================================
# 5. Find oil pixels
# ============================================================

rows, cols = np.where(oil)


if len(rows) == 0:

    print("No oil pixels found.")

    raise SystemExit


# ============================================================
# 6. Bounding box in pixel coordinates
# ============================================================

row_min = rows.min()
row_max = rows.max()

col_min = cols.min()
col_max = cols.max()


bbox_width_pixels = col_max - col_min + 1
bbox_height_pixels = row_max - row_min + 1


# ============================================================
# 7. Oil area
# ============================================================

oil_pixel_count = len(rows)

pixel_area_m2 = pixel_width * pixel_height

oil_area_m2 = oil_pixel_count * pixel_area_m2

oil_area_km2 = oil_area_m2 / 1_000_000


# ============================================================
# 8. Centroid in pixel coordinates
# ============================================================

centroid_row = rows.mean()
centroid_col = cols.mean()


# ============================================================
# 9. Convert centroid to map coordinates
# ============================================================

centroid_x, centroid_y = rasterio.transform.xy(
    image_transform,
    centroid_row,
    centroid_col
)


# ============================================================
# 10. Convert bounding-box corners to map coordinates
# ============================================================

top_left_x, top_left_y = rasterio.transform.xy(
    image_transform,
    row_min,
    col_min
)

bottom_right_x, bottom_right_y = rasterio.transform.xy(
    image_transform,
    row_max,
    col_max
)


# ============================================================
# 11. Print results
# ============================================================

print()
print("=" * 60)
print("OIL SPILL GEOMETRY ANALYSIS")
print("=" * 60)

print()
print("IMAGE")
print("-" * 60)

print("Width:", image_width)
print("Height:", image_height)

print("CRS:", image_crs)

print("Pixel width (map units):", pixel_width)
print("Pixel height (map units):", pixel_height)

print()
print("Image bounds:")
print(image_bounds)


print()
print("MASK")
print("-" * 60)

print("Mask shape:", mask.shape)
print("Mask CRS:", mask_crs)

print()
print("OIL PIXELS")
print("-" * 60)

print("Oil pixel count:", oil_pixel_count)

print("Oil area (m²):", oil_area_m2)

print("Oil area (km²):", oil_area_km2)


print()
print("BOUNDING BOX")
print("-" * 60)

print("Minimum row:", row_min)
print("Maximum row:", row_max)

print("Minimum column:", col_min)
print("Maximum column:", col_max)

print("Bounding box width (pixels):", bbox_width_pixels)

print("Bounding box height (pixels):", bbox_height_pixels)


print()
print("CENTROID")
print("-" * 60)

print("Centroid row:", centroid_row)

print("Centroid column:", centroid_col)

print()
print("Centroid map X:", centroid_x)

print("Centroid map Y:", centroid_y)


print()
print("BOUNDING BOX MAP COORDINATES")
print("-" * 60)

print("Top-left X:", top_left_x)

print("Top-left Y:", top_left_y)

print("Bottom-right X:", bottom_right_x)

print("Bottom-right Y:", bottom_right_y)


print()
print("=" * 60)