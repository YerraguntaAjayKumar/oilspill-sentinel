from pathlib import Path
import sys
from collections import Counter

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.patch_dataset import SARPatchDataset
from src.data_pipeline.scene_balanced_sampler import SceneBalancedSampler


def main():

    print("=" * 75)
    print("SCENE-BALANCED SAMPLER TEST")
    print("=" * 75)

    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=2,
    )

    sampler = SceneBalancedSampler(
        dataset=dataset,
        epoch_size=44005,
        seed=42,
    )

    print("\nGROUP QUOTAS")

    for group, quota in sampler.group_quotas.items():
        print(f"{group:20s}: {quota:,}")

    print("\nPOSITIVE OIL COVERAGE QUOTAS")

    for coverage, quota in sampler.coverage_quotas.items():
        print(f"{coverage:20s}: {quota:,}")

    # --------------------------------------------------
    # Generate one complete epoch
    # --------------------------------------------------

    indices = list(iter(sampler))

    assert len(indices) == 44005

    records = [
        dataset.records[index]
        for index in indices
    ]

    # --------------------------------------------------
    # Group distribution
    # --------------------------------------------------

    groups = Counter()

    for record in records:

        category = record["category"]
        oil_pixels = int(record["oil_pixels"])

        if category == "oil" and oil_pixels > 0:
            groups["positive_oil"] += 1

        elif category == "oil":
            groups["oil_empty"] += 1

        else:
            groups[category] += 1

    print("\nACTUAL GROUP DISTRIBUTION")

    for group, expected in sampler.group_quotas.items():

        actual = groups[group]

        print(
            f"{group:20s}: "
            f"{actual:,} / {expected:,}"
        )

        assert actual == expected

    # --------------------------------------------------
    # Coverage distribution
    # --------------------------------------------------

    coverage_counts = Counter(
        record["coverage_bin"]
        for record in records
        if record["category"] == "oil"
        and int(record["oil_pixels"]) > 0
    )

    print("\nACTUAL POSITIVE OIL COVERAGE")

    for coverage, expected in sampler.coverage_quotas.items():

        actual = coverage_counts[coverage]

        print(
            f"{coverage:20s}: "
            f"{actual:,} / {expected:,}"
        )

        assert actual == expected

    # --------------------------------------------------
    # Unique patches and repetition
    # --------------------------------------------------

    unique_count = len(set(indices))
    repeated_count = len(indices) - unique_count

    print("\nPATCH REUSE")

    print(f"Total draws:       {len(indices):,}")
    print(f"Unique patches:    {unique_count:,}")
    print(f"Repeated draws:    {repeated_count:,}")

    # --------------------------------------------------
    # Scene contribution
    # --------------------------------------------------

    scene_counts = Counter(
        record["scene_id"]
        for record in records
    )

    scene_values = sorted(
        scene_counts.values(),
        reverse=True,
    )

    top_10_count = max(
        1,
        int(len(scene_values) * 0.10)
    )

    top_10_contribution = (
        sum(scene_values[:top_10_count])
        / len(indices)
        * 100
    )

    print("\nSCENE BALANCE")

    print("Scenes represented:", len(scene_counts))
    print("Maximum patches from one scene:", scene_values[0])
    print(f"Top 10% scene contribution: {top_10_contribution:.2f}%")

    # --------------------------------------------------
    # Different epoch test
    # --------------------------------------------------

    second_epoch = list(iter(sampler))

    assert len(second_epoch) == 44005
    assert indices != second_epoch

    print("\nEpoch variation test PASSED.")

    # --------------------------------------------------
    # DataLoader integration
    # --------------------------------------------------

    print("\nTESTING SAMPLER + DATALOADER")

    sampler.set_epoch(0)

    loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
    )

    batch = next(iter(loader))

    print("Batch image shape:", tuple(batch["image"].shape))
    print("Batch mask shape:", tuple(batch["mask"].shape))
    print("Batch validity shape:", tuple(batch["valid_mask"].shape))
    print("Batch categories:", batch["category"])

    assert batch["image"].shape == (2, 2, 512, 512)
    assert batch["mask"].shape == (2, 1, 512, 512)

    print("\n" + "=" * 75)
    print("ALL SAMPLER TESTS PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()