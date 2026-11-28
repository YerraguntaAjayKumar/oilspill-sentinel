from pydantic import BaseModel


class DatasetSummary(BaseModel):
    total_scenes: int
    oil_scenes: int
    no_oil_scenes: int
    lookalike_scenes: int
    total_patches: int
    train_patches: int
    val_patches: int
    test_patches: int
    train_scenes: int
    val_scenes: int
    test_scenes: int
    patch_size: int = 512
    stride: int = 256
    total_batches: int = 6
    normalization_profile: dict = {}


class BatchInfo(BaseModel):
    batch_id: int
    total_scenes: int
    oil_scenes: int
    lookalike_scenes: int
    no_oil_scenes: int


class SceneRecord(BaseModel):
    scene_id: str
    category: str
    storage_batch: int
    scene_size_bytes: int
    selected_patches: int
