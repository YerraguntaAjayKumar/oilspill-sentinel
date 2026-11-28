import os
import numpy as np
import pandas as pd

from PIL import Image
from scipy import ndimage
from scipy.stats import rankdata


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "oilspill-detection-dataset-lfs"
)

IMAGE_DIR = os.path.join(
    DATASET_ROOT, "IMAGES", "IMG-RGB"
)

MASK_DIR = os.path.join(
    DATASET_ROOT, "IMAGES", "LABELS-1D"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "cantarell_histmatch_experiment"
)

PROBABILITY_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "cantarell_unet_evaluation",
    "probability_maps"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


IMAGE_NAMES = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]

THRESHOLD = 0.60


# ==================================================
# ROC-AUC WITHOUT SKLEARN
# ==================================================

def calculate_auc(positive_values, negative_values):

    positive_values = np.asarray(positive_values).ravel()
    negative_values = np.asarray(negative_values).ravel()

    if len(positive_values) == 0 or len(negative_values) == 0:
        return np.nan

    values = np.concatenate([
        positive_values,
        negative_values
    ])

    ranks = rankdata(values)

    n_positive = len(positive_values)
    n_negative = len(negative_values)

    positive_rank_sum = np.sum(ranks[:n_positive])

    auc = (
        positive_rank_sum
        - n_positive * (n_positive + 1) / 2
    ) / (n_positive * n_negative)

    return float(auc)


# ==================================================
# DISTRIBUTION OVERLAP
# ==================================================

def calculate_overlap(oil, sea, bins=100):

    oil = np.asarray(oil).ravel()
    sea = np.asarray(sea).ravel()

    combined = np.concatenate([oil, sea])

    minimum = float(np.min(combined))
    maximum = float(np.max(combined))

    if minimum == maximum:
        return 1.0

    oil_hist, edges = np.histogram(
        oil,
        bins=bins,
        range=(minimum, maximum),
        density=False
    )

    sea_hist, _ = np.histogram(
        sea,
        bins=edges,
        density=False
    )

    oil_hist = oil_hist / max(oil_hist.sum(), 1)
    sea_hist = sea_hist / max(sea_hist.sum(), 1)

    return float(np.minimum(oil_hist, sea_hist).sum())


# ==================================================
# TEXTURE FEATURES
# ==================================================

def calculate_texture_features(image):

    image = image.astype(np.float32)

    # Local standard deviation: 7x7
    mean = ndimage.uniform_filter(
        image, size=7, mode="reflect"
    )

    mean_squared = ndimage.uniform_filter(
        image ** 2, size=7, mode="reflect"
    )

    local_std = np.sqrt(
        np.maximum(mean_squared - mean ** 2, 0)
    )

    # Local contrast: maximum - minimum in 7x7
    local_max = ndimage.maximum_filter(
        image, size=7, mode="reflect"
    )

    local_min = ndimage.minimum_filter(
        image, size=7, mode="reflect"
    )

    local_contrast = local_max - local_min

    # Sobel gradient magnitude
    gx = ndimage.sobel(
        image, axis=1, mode="reflect"
    )

    gy = ndimage.sobel(
        image, axis=0, mode="reflect"
    )

    gradient = np.hypot(gx, gy)

    # Mean absolute difference from 8 neighbours
    padded = np.pad(image, 1, mode="reflect")
    center = padded[1:-1, 1:-1]

    differences = []

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):

            if dx == 0 and dy == 0:
                continue

            neighbour = padded[
                1 + dy:1 + dy + image.shape[0],
                1 + dx:1 + dx + image.shape[1]
            ]

            differences.append(
                np.abs(center - neighbour)
            )

    neighbourhood_variation = np.mean(
        differences, axis=0
    )

    return {
        "Intensity": image,
        "Local_Std": local_std,
        "Local_Contrast": local_contrast,
        "Gradient_Magnitude": gradient,
        "Neighbourhood_Variation": neighbourhood_variation,
    }


# ==================================================
# SPATIAL ANALYSIS
# ==================================================

def calculate_spatial_features(mask):

    structure = np.ones((3, 3), dtype=np.uint8)

    labels, component_count = ndimage.label(
        mask,
        structure=structure
    )

    component_sizes = np.bincount(
        labels.ravel()
    )[1:]

    oil_pixels = int(mask.sum())

    if oil_pixels == 0:
        return {
            "Oil_Pixels": 0,
            "Oil_Percentage": 0,
            "Component_Count": 0,
            "Mean_Component_Size": 0,
            "Largest_Component_Percentage": 0,
            "Boundary_To_Area_Ratio": 0,
            "Boundary_Oil_Pixels": 0,
        }

    largest_component = (
        int(component_sizes.max())
        if component_sizes.size else 0
    )

    eroded = ndimage.binary_erosion(
        mask,
        structure=structure,
        border_value=0
    )

    boundary = mask & ~eroded

    boundary_pixels = int(boundary.sum())

    return {
        "Oil_Pixels": oil_pixels,
        "Oil_Percentage": float(mask.mean() * 100),
        "Component_Count": int(component_count),
        "Mean_Component_Size": float(
            component_sizes.mean()
        ) if component_sizes.size else 0,
        "Largest_Component_Percentage": float(
            largest_component / oil_pixels * 100
        ),
        "Boundary_To_Area_Ratio": float(
            boundary_pixels / oil_pixels
        ),
        "Boundary_Oil_Pixels": boundary_pixels,
    }


# ==================================================
# MODEL PREDICTION ANALYSIS
# ==================================================

def calculate_prediction_metrics(probability, mask):

    oil = mask
    sea = ~mask

    predicted = probability >= THRESHOLD

    tp = int(np.sum(predicted & oil))
    fp = int(np.sum(predicted & sea))
    fn = int(np.sum(~predicted & oil))
    tn = int(np.sum(~predicted & sea))

    dice = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) else 0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0
    )

    oil_probabilities = probability[oil]
    sea_probabilities = probability[sea]

    return {
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Predicted_Oil_Percentage": float(
            predicted.mean() * 100
        ),
        "Oil_Mean_Probability": float(
            oil_probabilities.mean()
        ),
        "Sea_Mean_Probability": float(
            sea_probabilities.mean()
        ),
        "Oil_Median_Probability": float(
            np.median(oil_probabilities)
        ),
        "Sea_Median_Probability": float(
            np.median(sea_probabilities)
        ),
        "Probability_AUC": calculate_auc(
            oil_probabilities,
            sea_probabilities
        ),
        "Oil_Above_Threshold_Percentage": float(
            np.mean(oil_probabilities >= THRESHOLD) * 100
        ),
        "Sea_Above_Threshold_Percentage": float(
            np.mean(sea_probabilities >= THRESHOLD) * 100
        ),
    }


# ==================================================
# MAIN ANALYSIS
# ==================================================

def main():

    feature_results = []
    spatial_results = []
    model_results = []

    print("\n" + "=" * 85)
    print("COMBINED CANTARELL GENERALIZATION DIAGNOSTIC")
    print("=" * 85)

    for image_name in IMAGE_NAMES:

        print(f"\nProcessing: {image_name}")

        image_path = os.path.join(
            IMAGE_DIR,
            image_name + ".png"
        )

        mask_path = os.path.join(
            MASK_DIR,
            image_name + "_1D.png"
        )

        probability_path = os.path.join(
            PROBABILITY_DIR,
            image_name + "_probabilities.npy"
        )

        required_paths = [
            image_path,
            mask_path,
            probability_path
        ]

        missing = [
            path for path in required_paths
            if not os.path.exists(path)
        ]

        if missing:
            print("Missing required file:")
            for path in missing:
                print(path)
            continue

        image = np.asarray(
            Image.open(image_path).convert("L"),
            dtype=np.float32
        )

        raw_mask = np.asarray(
            Image.open(mask_path)
        )

        mask = raw_mask > 0

        probability = np.load(probability_path)

        if not (
            image.shape == mask.shape == probability.shape
        ):
            print("Shape mismatch. Skipping image.")
            print(
                image.shape,
                mask.shape,
                probability.shape
            )
            continue

        if not mask.any() or mask.all():
            print("Invalid oil/sea mask. Skipping image.")
            continue

        # ------------------------------------------
        # 1. INTENSITY AND TEXTURE DISTRIBUTIONS
        # ------------------------------------------

        features = calculate_texture_features(image)

        for feature_name, feature_map in features.items():

            oil_values = feature_map[mask]
            sea_values = feature_map[~mask]

            # Direction: lower values are expected in oil
            auc = calculate_auc(
                -oil_values,
                -sea_values
            )

            overlap = calculate_overlap(
                oil_values,
                sea_values
            )

            feature_results.append({
                "Image": image_name,
                "Feature": feature_name,
                "Oil_Mean": float(oil_values.mean()),
                "Sea_Mean": float(sea_values.mean()),
                "Oil_Median": float(np.median(oil_values)),
                "Sea_Median": float(np.median(sea_values)),
                "Oil_P90": float(np.percentile(oil_values, 90)),
                "Sea_P90": float(np.percentile(sea_values, 90)),
                "Oil_Sea_Overlap": overlap,
                "Oil_Lower_Value_AUC": auc,
            })

        # ------------------------------------------
        # 2. SPATIAL AND BOUNDARY ANALYSIS
        # ------------------------------------------

        spatial = calculate_spatial_features(mask)

        # Compare texture specifically at oil boundaries
        eroded = ndimage.binary_erosion(
            mask,
            structure=np.ones((3, 3)),
            border_value=0
        )

        boundary = mask & ~eroded
        interior = eroded

        for feature_name in [
            "Local_Std",
            "Local_Contrast",
            "Gradient_Magnitude",
            "Neighbourhood_Variation"
        ]:

            feature_map = features[feature_name]

            spatial[
                feature_name + "_Boundary_Mean"
            ] = float(
                feature_map[boundary].mean()
            ) if boundary.any() else np.nan

            spatial[
                feature_name + "_Interior_Mean"
            ] = float(
                feature_map[interior].mean()
            ) if interior.any() else np.nan

        spatial["Image"] = image_name
        spatial_results.append(spatial)

        # ------------------------------------------
        # 3. MODEL PROBABILITY ANALYSIS
        # ------------------------------------------

        prediction = calculate_prediction_metrics(
            probability,
            mask
        )

        prediction["Image"] = image_name
        model_results.append(prediction)

        # ------------------------------------------
        # CONSOLE SUMMARY
        # ------------------------------------------

        print(
            f"Dice: {prediction['Dice']:.4f} | "
            f"Probability AUC: {prediction['Probability_AUC']:.4f}"
        )

        print(
            f"Oil probability: "
            f"{prediction['Oil_Mean_Probability']:.4f} | "
            f"Sea probability: "
            f"{prediction['Sea_Mean_Probability']:.4f}"
        )

        print(
            f"Oil components: {spatial['Component_Count']} | "
            f"Largest component: "
            f"{spatial['Largest_Component_Percentage']:.2f}%"
        )

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    if not model_results:
        print("\nNo images were successfully analysed.")
        return

    feature_df = pd.DataFrame(feature_results)
    spatial_df = pd.DataFrame(spatial_results)
    model_df = pd.DataFrame(model_results)

    feature_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "combined_feature_separation.csv"
        ),
        index=False
    )

    spatial_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "combined_spatial_analysis.csv"
        ),
        index=False
    )

    model_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "combined_model_analysis.csv"
        ),
        index=False
    )

    # ----------------------------------------------
    # COMBINED IMAGE-LEVEL SUMMARY
    # ----------------------------------------------

    combined_df = model_df.merge(
        spatial_df,
        on="Image",
        how="left"
    )

    combined_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "combined_diagnostic_summary.csv"
        ),
        index=False
    )

    # ----------------------------------------------
    # FEATURE SEPARATION SUMMARY
    # ----------------------------------------------

    feature_summary = (
        feature_df.groupby("Feature")
        .agg(
            Mean_AUC=("Oil_Lower_Value_AUC", "mean"),
            Mean_Overlap=("Oil_Sea_Overlap", "mean"),
            Mean_Oil_Value=("Oil_Mean", "mean"),
            Mean_Sea_Value=("Sea_Mean", "mean"),
        )
        .reset_index()
    )

    feature_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "combined_feature_summary.csv"
        ),
        index=False
    )

    # ----------------------------------------------
    # FINAL CONSOLE REPORT
    # ----------------------------------------------

    print("\n" + "=" * 85)
    print("FEATURE SEPARATION SUMMARY")
    print("=" * 85)

    print(
        feature_summary.to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("IMAGE-LEVEL DIAGNOSTIC SUMMARY")
    print("=" * 85)

    print(
        combined_df[
            [
                "Image",
                "Dice",
                "Probability_AUC",
                "Oil_Percentage",
                "Component_Count",
                "Largest_Component_Percentage",
                "Boundary_To_Area_Ratio"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("ALL ANALYSES COMPLETED")
    print("=" * 85)

    print("\nFiles saved:")

    for filename in [
        "combined_feature_separation.csv",
        "combined_spatial_analysis.csv",
        "combined_model_analysis.csv",
        "combined_diagnostic_summary.csv",
        "combined_feature_summary.csv"
    ]:
        print(os.path.join(RESULTS_DIR, filename))


if __name__ == "__main__":
    main()

