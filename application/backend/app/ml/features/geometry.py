"""
Stage 2 — candidate-region extraction and geometric / contrast feature computation.

The 12 features computed here mirror the training-side extraction scripts
(`scripts/extract_oil_features_v2.py` and
`scripts/extract_hard_negative_features_v2.py`) so that the feature vector
handed to the Random Forest classifier has the same semantics as the vectors
the classifier was trained on:

    area_pixels, width_pixels, height_pixels, aspect_ratio,
    perimeter_pixels, compactness, touches_edge,
    relative_dark_contrast, relative_std, relative_p10, relative_p90,
    coefficient_variation

The training scripts rely on scipy.ndimage. To keep the application backend
free of a scipy dependency, connected-component labelling and the 5x5
morphological dilation used to build the background ring are re-implemented
here with NumPy only.
"""
from typing import Any, Dict, List

import numpy as np

# Scale floor used by the training-side feature extraction. The oil-side
# (v2) script uses 0.01 while the look-alike script uses 1e-8; 1e-8 is used
# here because it is the value used when the RF training dataset was assembled
# and it avoids collapsing the relative-* features to zero.
EPSILON = 1e-8
SCALE_FLOOR = 1e-8

FEATURE_NAMES = [
    "area_pixels",
    "width_pixels",
    "height_pixels",
    "aspect_ratio",
    "perimeter_pixels",
    "compactness",
    "touches_edge",
    "relative_dark_contrast",
    "relative_std",
    "relative_p10",
    "relative_p90",
    "coefficient_variation",
]


def _label_components(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labelling via iterative flood fill (NumPy only)."""
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    current_label = 0

    ys, xs = np.nonzero(binary)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if labels[start_y, start_x] != 0:
            continue

        current_label += 1
        stack = [(start_y, start_x)]
        labels[start_y, start_x] = current_label

        while stack:
            y, x = stack.pop()
            if y > 0 and binary[y - 1, x] and labels[y - 1, x] == 0:
                labels[y - 1, x] = current_label
                stack.append((y - 1, x))
            if y < height - 1 and binary[y + 1, x] and labels[y + 1, x] == 0:
                labels[y + 1, x] = current_label
                stack.append((y + 1, x))
            if x > 0 and binary[y, x - 1] and labels[y, x - 1] == 0:
                labels[y, x - 1] = current_label
                stack.append((y, x - 1))
            if x < width - 1 and binary[y, x + 1] and labels[y, x + 1] == 0:
                labels[y, x + 1] = current_label
                stack.append((y, x + 1))

    return labels, current_label


def _binary_dilate(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Binary dilation with a square structuring element (NumPy only)."""
    radius = kernel_size // 2
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    height, width = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            out |= padded[dy:dy + height, dx:dx + width]
    return out


def _perimeter(mask: np.ndarray) -> float:
    """Four-neighbour pixel-boundary length, matching the training scripts."""
    horizontal = np.sum(mask[:, 1:] != mask[:, :-1])
    vertical = np.sum(mask[1:, :] != mask[:-1, :])
    outer = (
        np.sum(mask[0, :])
        + np.sum(mask[-1, :])
        + np.sum(mask[:, 0])
        + np.sum(mask[:, -1])
    )
    return float(horizontal + vertical + outer)


def extract_region_features(
    image: np.ndarray,
    region_mask: np.ndarray,
    min_area: int = 5,
) -> Dict[str, float] | None:
    """
    Compute the 12 geometric / contrast features for a single candidate region.

    Args:
        image: Float SAR intensity image in [0, 1], shape (H, W).
        region_mask: Boolean mask isolating the region, shape (H, W).
        min_area: Regions smaller than this are rejected (returns None).

    Returns:
        Dict of feature name -> float, or None when the region is invalid.
    """
    mask = np.asarray(region_mask, dtype=bool)
    area = int(mask.sum())
    if area < min_area:
        return None

    ys, xs = np.where(mask)
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)

    perimeter = _perimeter(mask)
    compactness = (
        4.0 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
    )

    region_values = image[mask]

    dilated = _binary_dilate(mask, kernel_size=5)
    ring = dilated & ~mask
    if int(ring.sum()) < 5:
        ring = ~mask

    background_values = image[ring]
    if len(background_values) == 0:
        return None

    region_mean = float(np.mean(region_values))
    region_std = float(np.std(region_values))
    region_p10 = float(np.percentile(region_values, 10))
    region_p90 = float(np.percentile(region_values, 90))

    background_mean = float(np.mean(background_values))
    background_std = float(np.std(background_values))

    scale = max(background_std, SCALE_FLOOR)
    dark_contrast = background_mean - region_mean

    return {
        "area_pixels": float(area),
        "width_pixels": float(width),
        "height_pixels": float(height),
        "aspect_ratio": float(width / max(height, 1)),
        "perimeter_pixels": float(perimeter),
        "compactness": float(compactness),
        "touches_edge": float(
            xs.min() == 0
            or ys.min() == 0
            or xs.max() == image.shape[1] - 1
            or ys.max() == image.shape[0] - 1
        ),
        "relative_dark_contrast": float(dark_contrast / scale),
        "relative_std": float(region_std / scale),
        "relative_p10": float((background_mean - region_p10) / scale),
        "relative_p90": float((background_mean - region_p90) / scale),
        "coefficient_variation": float(
            region_std / max(abs(region_mean), EPSILON)
        ),
    }


def extract_candidate_regions(
    binary_mask: np.ndarray,
    image: np.ndarray,
    probability_map: np.ndarray | None = None,
    min_area: int = 5,
    max_regions: int = 200,
) -> List[Dict[str, Any]]:
    """
    Convert a binary segmentation mask into candidate regions with features.

    Args:
        binary_mask: 0/1 mask, shape (H, W).
        image: Float SAR intensity image in [0, 1], shape (H, W).
        probability_map: Optional probability map used to report per-region
            mean segmentation probability.
        min_area: Minimum region area in pixels.
        max_regions: Safety cap on the number of returned regions.

    Returns:
        List of region dicts with keys:
            region_id, area_pixels, bbox [x0, y0, x1, y1], centroid [x, y],
            segmentation_probability, features (dict).
    """
    binary = np.asarray(binary_mask).astype(bool)
    labels, count = _label_components(binary)
    if count == 0:
        return []

    regions: List[Dict[str, Any]] = []
    for region_id in range(1, count + 1):
        if len(regions) >= max_regions:
            break

        region_mask = labels == region_id
        features = extract_region_features(image, region_mask, min_area=min_area)
        if features is None:
            continue

        ys, xs = np.where(region_mask)
        seg_prob = 0.0
        if probability_map is not None:
            seg_prob = float(np.mean(probability_map[region_mask]))

        regions.append(
            {
                "region_id": region_id,
                "area_pixels": int(features["area_pixels"]),
                "bbox": [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max()),
                    int(ys.max()),
                ],
                "centroid": [float(xs.mean()), float(ys.mean())],
                "segmentation_probability": seg_prob,
                "features": features,
            }
        )

    # Largest regions first — most relevant for review.
    regions.sort(key=lambda r: r["area_pixels"], reverse=True)
    return regions
