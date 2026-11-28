import csv
import json
import os
from collections import OrderedDict
from pathlib import Path, PureWindowsPath

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class SARPatchDataset(Dataset):

    def __init__(
        self,
        project_root,
        split,
        manifest_path=None,
        normalization_path=None,
        cache_size=2,
        dataset_root=None,
        batch_manifest_path=None,
        storage_batch=None,
        staging_root=None,
    ):

        self.project_root = Path(project_root)
        self.split = split
        self.cache_size = cache_size

        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        if cache_size < 1:
            raise ValueError("cache_size must be at least 1.")

        if (batch_manifest_path is None) != (storage_batch is None):
            raise ValueError(
                "batch_manifest_path and storage_batch "
                "must be provided together."
            )

        if storage_batch is not None and storage_batch < 1:
            raise ValueError("storage_batch must be at least 1.")

        if split != "train" and storage_batch is not None:
            raise ValueError(
                "Storage-batch filtering is supported only "
                "for the training split."
            )

        if manifest_path is None:
            manifest_path = (
                self.project_root
                / "data/manifests/patch_manifest_512_stride256.csv"
            )

        if normalization_path is None:
            normalization_path = (
                self.project_root
                / "data/manifests/normalization_stats_train.json"
            )

        self.manifest_path = Path(manifest_path)
        self.normalization_path = Path(normalization_path)

        # --------------------------------------------------
        # Resolve original dataset root
        # --------------------------------------------------

        configured_root = (
            dataset_root
            or os.environ.get("SAR_DATASET_ROOT")
        )

        if configured_root is not None:
            self.dataset_root = Path(configured_root)
        else:
            self.dataset_root = (
                self.project_root.parent
                / "SAR_OilSpill_Datasets"
            )

        self.dataset_root = self.dataset_root.resolve()

        # --------------------------------------------------
        # Resolve optional staged storage configuration
        # --------------------------------------------------

        self.batch_manifest_path = (
            Path(batch_manifest_path)
            if batch_manifest_path is not None
            else None
        )

        self.storage_batch = storage_batch

        if staging_root is None:
            staging_root = os.environ.get("SAR_STAGING_ROOT")

        self.staging_root = (
            Path(staging_root).resolve()
            if staging_root is not None
            else None
        )

        self.staged_files = {}

        if self.storage_batch is not None:

            if self.staging_root is None:
                raise ValueError(
                    "staging_root or SAR_STAGING_ROOT "
                    "must be provided when using storage batches."
                )

            self._load_batch_manifest()

        # --------------------------------------------------
        # Load training normalization statistics
        # --------------------------------------------------

        with self.normalization_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            stats = json.load(f)

        if stats["channels"] != 2:
            raise ValueError(
                "Expected exactly two SAR channels."
            )

        normalization = stats["normalization"]

        self.mean = np.array(
            [
                normalization["channel_0"]["mean"],
                normalization["channel_1"]["mean"],
            ],
            dtype=np.float32,
        )

        self.std = np.array(
            [
                normalization["channel_0"]["standard_deviation"],
                normalization["channel_1"]["standard_deviation"],
            ],
            dtype=np.float32,
        )

        if np.any(self.std <= 0):
            raise ValueError(
                "Invalid normalization standard deviation."
            )

        # --------------------------------------------------
        # Load patch manifest
        # --------------------------------------------------

        self.records = []

        with self.manifest_path.open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as f:

            reader = csv.DictReader(f)

            required_columns = {
                "patch_id",
                "scene_id",
                "category",
                "split",
                "image_path",
                "mask_path",
                "image_height",
                "image_width",
                "row",
                "column",
                "patch_size",
            }

            missing = required_columns - set(
                reader.fieldnames or []
            )

            if missing:
                raise ValueError(
                    f"Missing manifest columns: {sorted(missing)}"
                )

            for record in reader:

                if record["split"] != split:
                    continue

                if (
                    self.storage_batch is not None
                    and record["scene_id"] not in self.staged_files
                ):
                    continue

                self.records.append(record)

        if not self.records:
            raise ValueError(
                f"No patches found for split: {split}"
            )

        # --------------------------------------------------
        # Validate patch configuration
        # --------------------------------------------------

        patch_sizes = {
            int(record["patch_size"])
            for record in self.records
        }

        if patch_sizes != {512}:
            raise ValueError(
                f"Unexpected patch sizes: {patch_sizes}"
            )

        self.patch_size = 512

        # --------------------------------------------------
        # Scene cache
        # --------------------------------------------------

        self.scene_cache = OrderedDict()

        scene_count = len({
            record["scene_id"]
            for record in self.records
        })

        print(
            f"SARPatchDataset initialized | "
            f"Split={split} | "
            f"Patches={len(self.records):,} | "
            f"Scenes={scene_count:,} | "
            f"Cache={cache_size} scenes"
        )

        print(f"Dataset root: {self.dataset_root}")

        if self.storage_batch is not None:
            print(
                f"Storage batch: {self.storage_batch} | "
                f"Staging root: {self.staging_root}"
            )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        """
        Do not copy cached TIFF arrays when a Dataset
        is transferred to a DataLoader worker.
        """

        state = self.__dict__.copy()
        state["scene_cache"] = OrderedDict()

        return state

    # ======================================================
    # LOAD AND VALIDATE BATCH MANIFEST
    # ======================================================

    def _load_batch_manifest(self):

        required_columns = {
            "scene_id",
            "category",
            "storage_batch",
            "image_path",
            "mask_path",
        }

        with self.batch_manifest_path.open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as f:

            reader = csv.DictReader(f)

            missing = required_columns - set(
                reader.fieldnames or []
            )

            if missing:
                raise ValueError(
                    "Batch manifest is missing columns: "
                    f"{sorted(missing)}"
                )

            for row in reader:

                if int(row["storage_batch"]) != self.storage_batch:
                    continue

                scene_id = row["scene_id"]
                category = row["category"]

                if category not in {
                    "oil",
                    "lookalike",
                    "no_oil",
                }:
                    raise ValueError(
                        f"Unexpected category for {scene_id}: "
                        f"{category}"
                    )

                if scene_id in self.staged_files:
                    raise ValueError(
                        f"Duplicate scene in batch manifest: {scene_id}"
                    )

                image_name = PureWindowsPath(
                    row["image_path"]
                ).name

                mask_name = PureWindowsPath(
                    row["mask_path"]
                ).name

                image_path = (
                    self.staging_root
                    / f"Batch_{self.storage_batch}"
                    / category
                    / "images"
                    / image_name
                )

                mask_path = (
                    self.staging_root
                    / f"Batch_{self.storage_batch}"
                    / category
                    / "masks"
                    / mask_name
                )

                self.staged_files[scene_id] = {
                    "category": category,
                    "image_path": image_path,
                    "mask_path": mask_path,
                }

        if not self.staged_files:
            raise ValueError(
                f"No scenes found for storage batch "
                f"{self.storage_batch} in {self.batch_manifest_path}"
            )

        print(
            f"Batch manifest loaded | "
            f"Batch={self.storage_batch} | "
            f"Scenes={len(self.staged_files):,}"
        )

    # ======================================================
    # CROSS-PLATFORM ORIGINAL PATH RESOLUTION
    # ======================================================

    def _resolve_dataset_path(self, original_path):

        original_path = str(original_path)

        direct_path = Path(original_path)

        if direct_path.is_file():
            return direct_path

        windows_path = PureWindowsPath(original_path)
        parts = windows_path.parts

        anchor_index = next(
            (
                index
                for index, part in enumerate(parts)
                if part.lower() == "sar_oilspill_datasets"
            ),
            None,
        )

        if anchor_index is None:
            raise FileNotFoundError(
                "Cannot resolve dataset path.\n"
                f"Original path: {original_path}\n"
                "Expected the path to contain "
                "'SAR_OilSpill_Datasets'."
            )

        relative_parts = parts[anchor_index + 1:]

        if not relative_parts:
            raise ValueError(
                f"Invalid dataset path: {original_path}"
            )

        resolved_path = self.dataset_root.joinpath(
            *relative_parts
        )

        if not resolved_path.is_file():
            raise FileNotFoundError(
                "Dataset file not found.\n"
                f"Original manifest path: {original_path}\n"
                f"Resolved path: {resolved_path}\n"
                f"Dataset root: {self.dataset_root}\n"
                "Check that SAR_DATASET_ROOT points to "
                "the correct dataset directory."
            )

        return resolved_path

    # ======================================================
    # RESOLVE IMAGE AND MASK FOR A SCENE
    # ======================================================

    def _resolve_scene_paths(self, record):

        scene_id = record["scene_id"]

        if self.storage_batch is not None:

            if scene_id not in self.staged_files:
                raise FileNotFoundError(
                    f"{scene_id} is not part of storage "
                    f"batch {self.storage_batch}."
                )

            staged = self.staged_files[scene_id]

            if staged["category"] != record["category"]:
                raise ValueError(
                    f"Category mismatch for {scene_id}: "
                    f"patch manifest={record['category']}, "
                    f"batch manifest={staged['category']}"
                )

            image_path = staged["image_path"]
            mask_path = staged["mask_path"]

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Staged image not found: {image_path}"
                )

            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Staged mask not found: {mask_path}"
                )

            return image_path, mask_path

        image_path = self._resolve_dataset_path(
            record["image_path"]
        )

        mask_path = self._resolve_dataset_path(
            record["mask_path"]
        )

        return image_path, mask_path

    # ======================================================
    # LOAD COMPLETE SCENE USING RASTERIO
    # ======================================================

    def _load_scene(self, record):

        scene_id = record["scene_id"]

        # Return cached scene if available.
        if scene_id in self.scene_cache:

            self.scene_cache.move_to_end(scene_id)

            return self.scene_cache[scene_id]

        image_path, mask_path = self._resolve_scene_paths(
            record
        )

        # --------------------------------------------------
        # Read image using Rasterio
        # --------------------------------------------------

        with rasterio.open(image_path) as src:

            if src.count != 2:
                raise ValueError(
                    f"{scene_id}: Expected 2 image bands, "
                    f"got {src.count}"
                )

            image = src.read()

            # Rasterio: CHW -> HWC
            image = np.transpose(
                image,
                (1, 2, 0),
            )

        # --------------------------------------------------
        # Read mask using Rasterio
        # --------------------------------------------------

        with rasterio.open(mask_path) as src:

            if src.count != 1:
                raise ValueError(
                    f"{scene_id}: Expected 1 mask band, "
                    f"got {src.count}"
                )

            mask = src.read(1)

        # --------------------------------------------------
        # Validate image
        # --------------------------------------------------

        if image.ndim != 3:
            raise ValueError(
                f"{scene_id}: Expected HWC image, "
                f"got {image.shape}"
            )

        if image.shape[2] != 2:
            raise ValueError(
                f"{scene_id}: Expected 2 channels, "
                f"got {image.shape}"
            )

        if image.dtype != np.float32:
            raise ValueError(
                f"{scene_id}: Expected float32 image, "
                f"got {image.dtype}"
            )

        # --------------------------------------------------
        # Validate mask
        # --------------------------------------------------

        if mask.ndim != 2:
            raise ValueError(
                f"{scene_id}: Expected HW mask, "
                f"got {mask.shape}"
            )

        if mask.dtype != np.uint8:
            raise ValueError(
                f"{scene_id}: Expected uint8 mask, "
                f"got {mask.dtype}"
            )

        unique_values = np.unique(mask)

        if not np.isin(unique_values, [0, 1]).all():
            raise ValueError(
                f"{scene_id}: Unexpected mask values "
                f"{unique_values}"
            )

        expected_height = int(record["image_height"])
        expected_width = int(record["image_width"])

        if image.shape[:2] != (
            expected_height,
            expected_width,
        ):
            raise ValueError(
                f"{scene_id}: Image dimensions "
                "do not match manifest."
            )

        if mask.shape != (
            expected_height,
            expected_width,
        ):
            raise ValueError(
                f"{scene_id}: Mask dimensions "
                "do not match manifest."
            )

        # --------------------------------------------------
        # Store arrays in bounded LRU cache
        # --------------------------------------------------

        scene_data = (image, mask)

        self.scene_cache[scene_id] = scene_data

        while len(self.scene_cache) > self.cache_size:
            self.scene_cache.popitem(last=False)

        return scene_data

    # ======================================================
    # EXTRACT PATCH
    # ======================================================

    def __getitem__(self, index):

        record = self.records[index]

        image, mask = self._load_scene(record)

        row = int(record["row"])
        col = int(record["column"])
        size = self.patch_size

        # --------------------------------------------------
        # Extract exact image and mask patches
        # --------------------------------------------------

        image_patch = image[
            row:row + size,
            col:col + size,
            :
        ]

        mask_patch = mask[
            row:row + size,
            col:col + size
        ]

        if image_patch.shape != (size, size, 2):
            raise ValueError(
                f"{record['patch_id']}: "
                f"Invalid image patch shape {image_patch.shape}"
            )

        if mask_patch.shape != (size, size):
            raise ValueError(
                f"{record['patch_id']}: "
                f"Invalid mask patch shape {mask_patch.shape}"
            )

        # --------------------------------------------------
        # Identify valid pixels
        # --------------------------------------------------

        valid_mask = np.isfinite(
            image_patch
        ).all(axis=2)

        # --------------------------------------------------
        # Normalize image using training statistics
        # --------------------------------------------------

        image_patch = image_patch.astype(
            np.float32,
            copy=True,
        )

        image_patch -= self.mean.reshape(1, 1, 2)
        image_patch /= self.std.reshape(1, 1, 2)

        image_patch[~valid_mask] = 0.0

        # --------------------------------------------------
        # Convert HWC -> CHW
        # --------------------------------------------------

        image_patch = np.transpose(
            image_patch,
            (2, 0, 1),
        ).copy()

        # --------------------------------------------------
        # Convert arrays to PyTorch tensors
        # --------------------------------------------------

        image_tensor = torch.from_numpy(image_patch)

        mask_tensor = torch.from_numpy(
            mask_patch.astype(
                np.float32,
                copy=True,
            )
        ).unsqueeze(0)

        valid_tensor = torch.from_numpy(
            valid_mask.copy()
        ).unsqueeze(0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "patch_id": record["patch_id"],
            "scene_id": record["scene_id"],
            "category": record["category"],
            "coverage_bin": record.get(
                "coverage_bin",
                "",
            ),
        }