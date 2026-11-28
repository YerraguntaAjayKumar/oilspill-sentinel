from typing import Optional
from pydantic import BaseModel


class MetricSet(BaseModel):
    dice: Optional[float] = None
    iou: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    threshold: Optional[float] = None


class ExperimentRecord(BaseModel):
    experiment_id: str
    name: str
    model_type: str
    model_architecture: str
    dataset_description: str
    metrics: MetricSet
    created_date: str
    notes: str = ""
    source: str = "reported"  # "reported", "computed", "imported"
