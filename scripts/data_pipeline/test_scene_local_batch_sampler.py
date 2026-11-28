from pathlib import Path
from collections import Counter

from src.data_pipeline.patch_dataset import SARPatchDataset
from src.data_pipeline.scene_balanced_sampler import SceneBalancedSampler
from src.data_pipeline.scene_local_batch_sampler import SceneLocalBatchSampler


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path.cwd()

EPOCH_SIZE = 44005
BATCH_SIZE = 8
SEED = 42

EXPECTED_GROUPS = {
    "positive_oil": 19802,
    "oil_empty": 4401,
    "no_oil": 9901,
    "lookalike": 9901,
}

EXPECTED_COVERAGE = {
    "trace": 1980,
    "very_low": 2970,
    "low": 2970,
    "moderate": 4951,
    "high": 4951,
    "very_high": 1980,
}


print("=" * 75)
print("SCENE-LOCAL BATCH SAMPLER TEST")
print("=" * 75)


# =========================================================
# HELPER: ANALYZE SAMPLING DISTRIBUTION
# =========================================================

def analyze_distribution(dataset, indices):

    groups = Counter()
    coverage = Counter()
    categories = Counter()

    for index in indices:

        record = dataset.records[index]

        category = record["category"]
        coverage_bin = record["coverage_bin"]

        categories[category] += 1

        if category == "oil" and coverage_bin != "empty":
            groups["positive_oil"] += 1
            coverage[coverage_bin] += 1

        elif category == "oil":
            groups["oil_empty"] += 1

        elif category == "no_oil":
            groups["no_oil"] += 1

        elif category == "lookalike":
            groups["lookalike"] += 1

        else:
            raise ValueError(
                f"Unexpected category: {category}"
            )

    return categories, groups, coverage


# =========================================================
# HELPER: VERIFY BATCH SCENE LOCALITY
# =========================================================

def verify_scene_locality(dataset, batches):

    for batch_number, batch in enumerate(batches):

        assert 1 <= len(batch) <= BATCH_SIZE, (
            f"Invalid batch size in batch {batch_number}"
        )

        scenes = {
            dataset.records[index]["scene_id"]
            for index in batch
        }

        assert len(scenes) == 1, (
            f"Batch {batch_number} contains multiple scenes."
        )


# =========================================================
# 1. LOAD TRAINING DATASET
# =========================================================

dataset = SARPatchDataset(
    project_root=PROJECT_ROOT,
    split="train",
    cache_size=2,
)


# =========================================================
# 2. GENERATE REFERENCE PATCH SELECTION
# =========================================================

reference_sampler = SceneBalancedSampler(
    dataset=dataset,
    epoch_size=EPOCH_SIZE,
    seed=SEED,
)

reference_indices = list(iter(reference_sampler))

assert len(reference_indices) == EPOCH_SIZE

print("\nREFERENCE SAMPLER")
print("Selected patches:", len(reference_indices))


# =========================================================
# 3. INITIALIZE SCENE-LOCAL BATCH SAMPLER
# =========================================================

base_sampler = SceneBalancedSampler(
    dataset=dataset,
    epoch_size=EPOCH_SIZE,
    seed=SEED,
)

batch_sampler = SceneLocalBatchSampler(
    dataset=dataset,
    sampler=base_sampler,
    batch_size=BATCH_SIZE,
    seed=SEED,
)


# =========================================================
# 4. PREPARE AND CONSUME EPOCH 0
# =========================================================

expected_batch_count = len(batch_sampler)

batches = list(iter(batch_sampler))

flattened_indices = [
    index
    for batch in batches
    for index in batch
]


# =========================================================
# 5. VERIFY PATCH SELECTION PRESERVATION
# =========================================================

assert len(flattened_indices) == EPOCH_SIZE

assert Counter(flattened_indices) == Counter(reference_indices), (
    "Patch selection frequencies differ from reference sampler."
)

print("\nPATCH SELECTION VALIDATION")
print("Expected patches:", len(reference_indices))
print("Actual patches:", len(flattened_indices))
print("Patch frequencies preserved: PASSED")


# =========================================================
# 6. VERIFY SCENE LOCALITY
# =========================================================

verify_scene_locality(dataset, batches)

print("\nSCENE LOCALITY VALIDATION")
print("Total batches:", len(batches))
print("Every batch contains exactly one scene: PASSED")


# =========================================================
# 7. ANALYZE BATCH SIZES
# =========================================================

batch_size_distribution = Counter(
    len(batch) for batch in batches
)

full_batches = sum(
    1 for batch in batches
    if len(batch) == BATCH_SIZE
)

partial_batches = len(batches) - full_batches

average_batch_size = (
    len(flattened_indices) / len(batches)
)

print("\nBATCH SIZE ANALYSIS")

for size in sorted(batch_size_distribution):
    print(
        f"Batch size {size}: "
        f"{batch_size_distribution[size]:,}"
    )

print("Expected batches:", expected_batch_count)
print("Actual batches:", len(batches))
print("Full batches:", full_batches)
print("Partial batches:", partial_batches)
print(f"Average batch size: {average_batch_size:.2f}")
print("Maximum batch size:", max(map(len, batches)))


# =========================================================
# 8. VERIFY EPOCH 0 SAMPLING DISTRIBUTION
# =========================================================

categories, groups, coverage = analyze_distribution(
    dataset,
    flattened_indices,
)

assert dict(groups) == EXPECTED_GROUPS, (
    f"Unexpected sampling groups: {dict(groups)}"
)

assert dict(coverage) == EXPECTED_COVERAGE, (
    f"Unexpected coverage distribution: {dict(coverage)}"
)

print("\nCATEGORY DISTRIBUTION")

for category, count in sorted(categories.items()):
    print(f"{category}: {count:,}")

print("\nSAMPLING GROUP DISTRIBUTION")

for group, count in sorted(groups.items()):
    print(f"{group}: {count:,}")

print("\nPOSITIVE OIL COVERAGE DISTRIBUTION")

for coverage_bin, count in sorted(coverage.items()):
    print(f"{coverage_bin}: {count:,}")

print("\nEPOCH 0 SAMPLING DISTRIBUTION: PASSED")


# =========================================================
# 9. VERIFY BATCH COUNT
# =========================================================

assert len(batches) == expected_batch_count

assert sum(len(batch) for batch in batches) == EPOCH_SIZE

print("\nBATCH COUNT VALIDATION")
print("Expected batches:", expected_batch_count)
print("Actual batches:", len(batches))
print("Total patches:", sum(len(batch) for batch in batches))
print("PASSED")


# =========================================================
# 10. VERIFY EPOCH 1
# =========================================================

batch_sampler.set_epoch(1)

epoch_1_batches = list(iter(batch_sampler))

epoch_1_indices = [
    index
    for batch in epoch_1_batches
    for index in batch
]

# Total patch count must remain unchanged.
assert len(epoch_1_indices) == EPOCH_SIZE

# Sampling distributions must remain unchanged.
epoch_1_categories, epoch_1_groups, epoch_1_coverage = (
    analyze_distribution(dataset, epoch_1_indices)
)

assert dict(epoch_1_groups) == EXPECTED_GROUPS

assert dict(epoch_1_coverage) == EXPECTED_COVERAGE

# Scene locality must remain unchanged.
verify_scene_locality(dataset, epoch_1_batches)

# Ordering should change between epochs.
assert epoch_1_batches != batches, (
    "Batch ordering did not change between epochs."
)

print("\nEPOCH 1 VALIDATION")
print("Total selections:", len(epoch_1_indices))
print("Sampling group proportions: PASSED")
print("Coverage-bin proportions: PASSED")
print("Scene locality: PASSED")
print("Batch ordering changes: PASSED")

print("\nEPOCH 1 GROUP DISTRIBUTION")

for group, count in sorted(epoch_1_groups.items()):
    print(f"{group}: {count:,}")

print("\nEPOCH 1 COVERAGE DISTRIBUTION")

for coverage_bin, count in sorted(epoch_1_coverage.items()):
    print(f"{coverage_bin}: {count:,}")


# =========================================================
# 11. FINAL VALIDATION
# =========================================================

print("\n" + "=" * 75)
print("FINAL VALIDATION SUMMARY")
print("=" * 75)

print("Training patches per epoch:", EPOCH_SIZE)
print("Configured batch size:", BATCH_SIZE)
print("Epoch 0 batches:", len(batches))
print("Epoch 1 batches:", len(epoch_1_batches))
print("Patch selection integrity: PASSED")
print("Sampling group integrity: PASSED")
print("Coverage-bin integrity: PASSED")
print("Scene locality: PASSED")
print("Epoch variation: PASSED")

print("\n" + "=" * 75)
print("ALL SCENE-LOCAL BATCH SAMPLER TESTS PASSED")
print("=" * 75)