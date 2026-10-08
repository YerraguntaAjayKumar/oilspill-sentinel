import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


# ============================================================
# TRAINING NORMALIZATION STATISTICS
# ============================================================

TRAIN_MEAN = -22.79381512042389
TRAIN_STD = 4.4449169709643614


# ============================================================
# DATASET
# ============================================================

class OilSpillDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        augment=False
    ):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.augment = augment

        # Find all image patches
        self.image_paths = sorted(
            self.image_dir.glob("*.tif")
        )

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No TIFF files found in {self.image_dir}"
            )

        # Check that every image has a matching mask
        for image_path in self.image_paths:

            mask_path = self.mask_dir / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Mask not found for {image_path.name}"
                )

        print(
            f"Dataset initialized: "
            f"{len(self.image_paths)} patches"
        )

    # ========================================================
    # NUMBER OF SAMPLES
    # ========================================================

    def __len__(self):

        return len(self.image_paths)

    # ========================================================
    # LOAD IMAGE
    # ========================================================

    def _load_image(self, path):

        with rasterio.open(path) as src:
            image = src.read(1)

        return image.astype(np.float32)

    # ========================================================
    # LOAD MASK
    # ========================================================

    def _load_mask(self, path):

        with rasterio.open(path) as src:
            mask = src.read(1)

        # Ensure binary mask
        mask = mask > 0

        return mask.astype(np.float32)

    # ========================================================
    # AUGMENTATION
    # ========================================================

    def _augment(self, image, mask):

        # Horizontal flip
        if random.random() < 0.5:

            image = np.fliplr(image)
            mask = np.fliplr(mask)

        # Vertical flip
        if random.random() < 0.5:

            image = np.flipud(image)
            mask = np.flipud(mask)

        # Random 90-degree rotation
        rotation = random.randint(0, 3)

        if rotation > 0:

            image = np.rot90(
                image,
                k=rotation
            )

            mask = np.rot90(
                mask,
                k=rotation
            )

        return image, mask

    # ========================================================
    # GET ONE SAMPLE
    # ========================================================

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        mask_path = (
            self.mask_dir /
            image_path.name
        )

        # Load
        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)

        # Normalize
        image = (
            image - TRAIN_MEAN
        ) / TRAIN_STD

        # Augmentation only for training
        if self.augment:

            image, mask = self._augment(
                image,
                mask
            )

        # Make arrays contiguous
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        # Add channel dimension
        image = np.expand_dims(
            image,
            axis=0
        )

        mask = np.expand_dims(
            mask,
            axis=0
        )

        # Convert to PyTorch tensors
        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        return image, mask