from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class AnalysisStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ClassificationResult(str, Enum):
    OIL = "oil"
    LOOKALIKE = "lookalike"
    NO_OIL = "no_oil"
    UNKNOWN = "unknown"


class AnalysisRecord(BaseModel):
    analysis_id: str
    image_id: str
    original_filename: str
    upload_timestamp: str
    model_id: str
    model_version: str
    preprocessing_profile_id: str
    threshold: float = 0.6
    predicted_oil_pixel_pct: Optional[float] = None
    classification_result: ClassificationResult = ClassificationResult.UNKNOWN
    classification_score: Optional[float] = None
    processing_status: AnalysisStatus = AnalysisStatus.PENDING
    processing_duration_ms: Optional[int] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_bands: Optional[int] = None
    prediction_output_path: Optional[str] = None
    probability_map_path: Optional[str] = None
    regions_path: Optional[str] = None
    region_count: Optional[int] = None
    oil_region_count: Optional[int] = None
    lookalike_region_count: Optional[int] = None
    stage2_model_id: Optional[str] = None
    segmentation_mode: Optional[str] = None
    error_message: Optional[str] = None
    notes: str = ""


class RegionResult(BaseModel):
    """A single candidate region produced by Stage 2."""

    region_id: int
    area_pixels: int
    bbox: List[int]  # [x0, y0, x1, y1] in pixel coordinates
    centroid: List[float]  # [x, y]
    segmentation_probability: float  # mean U-Net probability inside region
    features: Dict[str, float] = {}
    classification_label: str = "unknown"  # "oil" | "lookalike" | "unknown"
    classification_probability: Optional[float] = None
    classification_available: bool = False


class ClassificationSummary(BaseModel):
    total_regions: int = 0
    oil_regions: int = 0
    lookalike_regions: int = 0
    classification_available: bool = False
    classification_model_id: Optional[str] = None


class PredictionResult(BaseModel):
    analysis_id: str
    oil_pixel_count: int
    total_pixel_count: int
    oil_pixel_percentage: float
    threshold_used: float
    model_id: str
    processing_duration_ms: int
    prediction_map_available: bool = False
    probability_map_available: bool = False
    binary_mask_available: bool = False
    overlay_available: bool = False
    regions_available: bool = False
    region_count: int = 0
    classification: ClassificationSummary = ClassificationSummary()
    classification_result: ClassificationResult = ClassificationResult.UNKNOWN
    classification_score: Optional[float] = None
    warning: str = ""


class AnalysisStatusResponse(BaseModel):
    analysis_id: str
    processing_status: AnalysisStatus
    progress_percent: int = 0
    stage: str = ""
    error_message: Optional[str] = None


class UploadResponse(BaseModel):
    analysis_id: str
    image_id: str
    filename: str
    file_size_bytes: int
    width: int
    height: int
    bands: int
    message: str = "Image uploaded successfully"
