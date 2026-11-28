from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.patch_dataset import SARPatchDataset


def test_split(split):

    print("\n" + "=" * 75)
    print(f"TESTING {split.upper()} DATASET")
    print("=" * 75)

    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split=split,
        cache_size=2,
    )

    print(f"Dataset size: {len(dataset):,}")

    # --------------------------------------------------
    # Test individual patches
    # --------------------------------------------------

    sample_count = min(5, len(dataset))

    for index in range(sample_count):

        sample = dataset[index]

        image = sample["image"]
        mask = sample["mask"]
        valid = sample["valid_mask"]

        assert image.shape == (2, 512, 512)
        assert mask.shape == (1, 512, 512)
        assert valid.shape == (1, 512, 512)

        assert image.dtype == torch.float32
        assert mask.dtype == torch.float32
        assert valid.dtype == torch.bool

        assert torch.isfinite(image).all()

        assert torch.all(
            (mask == 0) | (mask == 1)
        )

        assert torch.all(
            image[:, ~valid.squeeze(0)] == 0
        )

        print(
            f"\nPatch {index + 1}: {sample['patch_id']}"
        )

        print(f"  Scene:          {sample['scene_id']}")
        print(f"  Category:       {sample['category']}")
        print(f"  Coverage:       {sample['coverage_bin']}")
        print(f"  Image shape:    {tuple(image.shape)}")
        print(f"  Mask shape:     {tuple(mask.shape)}")
        print(f"  Valid pixels:   {valid.sum().item():,}")
        print(f"  Oil pixels:     {mask.sum().item():,.0f}")
        print(f"  Image range:    [{image.min():.3f}, {image.max():.3f}]")

    # --------------------------------------------------
    # Test DataLoader batching
    # --------------------------------------------------

    print("\nTesting DataLoader batching...")

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    batch = next(iter(loader))

    assert batch["image"].shape == (2, 2, 512, 512)
    assert batch["mask"].shape == (2, 1, 512, 512)
    assert batch["valid_mask"].shape == (2, 1, 512, 512)

    print("Batch image shape:", tuple(batch["image"].shape))
    print("Batch mask shape:", tuple(batch["mask"].shape))
    print("Batch validity shape:", tuple(batch["valid_mask"].shape))
    print("Batch categories:", batch["category"])

    # --------------------------------------------------
    # Report cache status
    # --------------------------------------------------

    print("\nCache status:")
    print("Cached scenes:", len(dataset.scene_cache))
    print("Cache capacity:", dataset.cache_size)

    assert len(dataset.scene_cache) <= dataset.cache_size

    print(f"\n{split.upper()} TEST PASSED")


def main():

    print("=" * 75)
    print("SAR PATCH DATASET AND DATALOADER SMOKE TEST")
    print("=" * 75)

    print("PyTorch version:", torch.__version__)
    print("Device: CPU")

    for split in ["train", "validation", "test"]:
        test_split(split)

    print("\n" + "=" * 75)
    print("ALL DATASET AND DATALOADER TESTS PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()