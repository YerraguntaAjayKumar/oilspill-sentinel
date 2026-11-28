from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.patch_dataset import SARPatchDataset


def find_record(dataset, category, positive_only=False):

    for index, record in enumerate(dataset.records):

        if record["category"] != category:
            continue

        if positive_only and int(record["oil_pixels"]) == 0:
            continue

        return index

    raise RuntimeError(
        f"No suitable patch found: "
        f"category={category}, positive_only={positive_only}"
    )


def inspect_patch(dataset, index, description):

    sample = dataset[index]

    image = sample["image"]
    mask = sample["mask"]
    valid = sample["valid_mask"]

    record = dataset.records[index]

    actual_oil_pixels = int(mask.sum().item())
    expected_oil_pixels = int(record["oil_pixels"])

    assert image.shape == (2, 512, 512)
    assert mask.shape == (1, 512, 512)
    assert valid.shape == (1, 512, 512)

    assert actual_oil_pixels == expected_oil_pixels, (
        f"Mask mismatch for {record['patch_id']}: "
        f"actual={actual_oil_pixels}, "
        f"manifest={expected_oil_pixels}"
    )

    assert torch.isfinite(image).all()

    assert torch.all((mask == 0) | (mask == 1))

    assert torch.all(
        image[:, ~valid.squeeze(0)] == 0
    )

    print(f"\n{description}")
    print("-" * 60)
    print("Patch ID:", sample["patch_id"])
    print("Scene ID:", sample["scene_id"])
    print("Category:", sample["category"])
    print("Coverage:", sample["coverage_bin"])
    print("Oil pixels:", actual_oil_pixels)
    print("Valid pixels:", valid.sum().item())
    print("Image range:", image.min().item(), "to", image.max().item())

    return sample


def main():

    print("=" * 70)
    print("PATCH DATASET EDGE-CASE TEST")
    print("=" * 70)

    datasets = {}

    for split in ["train", "validation", "test"]:

        datasets[split] = SARPatchDataset(
            project_root=PROJECT_ROOT,
            split=split,
            cache_size=2,
        )

    # --------------------------------------------------
    # 1. Positive oil patches in all three splits
    # --------------------------------------------------

    print("\n1. POSITIVE OIL PATCH TEST")

    for split, dataset in datasets.items():

        index = find_record(
            dataset,
            category="oil",
            positive_only=True,
        )

        inspect_patch(
            dataset,
            index,
            f"{split.upper()} POSITIVE OIL",
        )

    # --------------------------------------------------
    # 2. No-oil and lookalike negative patches
    # --------------------------------------------------

    print("\n2. NEGATIVE CATEGORY TESTS")

    train_dataset = datasets["train"]

    for category in ["no_oil", "lookalike"]:

        index = find_record(
            train_dataset,
            category=category,
        )

        sample = inspect_patch(
            train_dataset,
            index,
            f"TRAIN {category.upper()}",
        )

        assert sample["mask"].sum().item() == 0, (
            f"{category} patch unexpectedly contains oil pixels"
        )

    # --------------------------------------------------
    # 3. Cache eviction test
    # --------------------------------------------------

    print("\n3. CACHE EVICTION TEST")

    dataset = train_dataset

    distinct_scene_indices = []

    seen_scenes = set()

    for index, record in enumerate(dataset.records):

        scene_id = record["scene_id"]

        if scene_id not in seen_scenes:

            seen_scenes.add(scene_id)
            distinct_scene_indices.append(index)

        if len(distinct_scene_indices) == 3:
            break

    assert len(distinct_scene_indices) == 3

    for index in distinct_scene_indices:

        sample = dataset[index]

        print(
            "Loaded:",
            sample["scene_id"],
            "| Cached scenes:",
            len(dataset.scene_cache),
        )

        assert len(dataset.scene_cache) <= 2

    assert len(dataset.scene_cache) == 2

    print("\nCache eviction test PASSED.")

    # --------------------------------------------------
    # Final result
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL EDGE-CASE TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()