from typing import Optional
from pydantic import BaseModel


class PreprocessingProfile(BaseModel):
    profile_id: str
    name: str
    input_channels: int
    channel_order: list[str] = []
    normalization_method: str  # "divide_255", "zscore", "none"
    mean: list[float] = []
    std: list[float] = []
    input_format: str = ""  # "png", "tiff"
    patch_size: Optional[int] = None
    expected_dtype: str = "float32"
    notes: str = ""


class ModelEntry(BaseModel):
    model_id: str
    name: str
    model_type: str  # "segmentation", "classification"
    version: str
    architecture: str
    checkpoint_filename: str  # just filename, not full path
    preprocessing_profile_id: str
    input_requirements: dict = {}
    output_format: str = ""
    metrics: dict = {}
    registration_date: str
    is_active: bool = False
    notes: str = ""


class ModelRegistration(BaseModel):
    name: str
    model_type: str
    version: str
    architecture: str
    checkpoint_filename: str
    preprocessing_profile_id: str
    metrics: dict = {}
    notes: str = ""
