"""
Preprocessing profiles for SAR data.

Each profile is a dict that maps directly to the PreprocessingProfile schema.
"""

PROFILE_DEEP_SAR_PNG_V1 = {
    "profile_id": "deep_sar_png_v1",
    "name": "Deep SAR PNG v1 (single-channel)",
    "input_channels": 1,
    "channel_order": ["VV (single-channel)"],
    "normalization_method": "divide_255",
    "mean": [],
    "std": [],
    "input_format": "png",
    "patch_size": None,
    "expected_dtype": "float32",
    "notes": "Used for unet_deep_sar_sentinel_best.pth - single channel PNG, divide by 255",
}

PROFILE_GEOMETRIC_FEATURES_V1 = {
    "profile_id": "geometric_features_v1",
    "name": "Geometric Features v1 (feature-based)",
    "input_channels": 0,
    "channel_order": [],
    "normalization_method": "none",
    "mean": [],
    "std": [],
    "input_format": "",
    "patch_size": None,
    "expected_dtype": "float32",
    "notes": "12 geometric features for Random Forest classifier",
}

PROFILE_TIFF_2CH_ZSCORE_V1 = {
    "profile_id": "tiff_2ch_zscore_v1",
    "name": "TIFF 2-channel z-score v1",
    "input_channels": 2,
    "channel_order": ["VH", "VV"],
    "normalization_method": "zscore",
    "mean": [-31.356644703099956, -19.715735121644666],
    "std": [7.768954286689027, 6.117462251333648],
    "input_format": "tiff",
    "patch_size": 512,
    "expected_dtype": "float32",
    "notes": "For new 2-channel training pipeline - not yet trained",
}

ALL_PROFILES = [
    PROFILE_DEEP_SAR_PNG_V1,
    PROFILE_GEOMETRIC_FEATURES_V1,
    PROFILE_TIFF_2CH_ZSCORE_V1,
]

PROFILES_BY_ID = {p["profile_id"]: p for p in ALL_PROFILES}
