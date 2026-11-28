import csv
import gc
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.data_pipeline.patch_dataset import SARPatchDataset
from src.data_pipeline.scene_balanced_sampler import SceneBalancedSampler


PROJECT_ROOT = Path.cwd()
PATCH_MANIFEST = (
    PROJECT_ROOT / "data" / "manifests"
    / "patch_manifest_512_stride256.csv"
)

EPOCH_SIZE = 44005
SAMPLE_SIZE = 128
SCENES_REQUIRED = 16
PATCHES_PER_SCENE = 8
BATCH_SIZE = 8
CACHE_SIZE = 2
SEED = 42


def load_scene_ids():
    scene_ids = []

    with PATCH_MANIFEST.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == "train":
                scene_ids.append(row["scene_id"])

    return scene_ids


def select_balanced_patches(selected_indices, scene_ids):
    """Select 8 distinct patches from each of 16 scenes."""

    scene_pools = defaultdict(set)

    for index in selected_indices:
        scene_pools[scene_ids[index]].add(index)

    eligible_scenes = [
        scene for scene, indices in scene_pools.items()
        if len(indices) >= PATCHES_PER_SCENE
    ]

    rng = random.Random(SEED + 200)
    rng.shuffle(eligible_scenes)

    if len(eligible_scenes) < SCENES_REQUIRED:
        raise RuntimeError(
            f"Only {len(eligible_scenes)} eligible scenes found."
        )

    chosen_scenes = eligible_scenes[:SCENES_REQUIRED]

    selected = []

    for scene in chosen_scenes:
        candidates = sorted(scene_pools[scene])
        rng.shuffle(candidates)

        selected.extend(candidates[:PATCHES_PER_SCENE])

    if len(selected) != SAMPLE_SIZE:
        raise RuntimeError(
            f"Expected {SAMPLE_SIZE} patches, got {len(selected)}."
        )

    return selected


def create_local_order(indices, scene_ids):
    groups = defaultdict(list)

    for index in indices:
        groups[scene_ids[index]].append(index)

    rng = random.Random(SEED + 300)
    batches = []

    for group in groups.values():
        rng.shuffle(group)

        for start in range(0, len(group), BATCH_SIZE):
            batches.append(group[start:start + BATCH_SIZE])

    rng.shuffle(batches)

    return [index for batch in batches for index in batch]


def count_transitions(indices, scene_ids):
    return sum(
        scene_ids[a] != scene_ids[b]
        for a, b in zip(indices, indices[1:])
    )


def run_trial(label, indices, trial_number):
    print(f"\n{label} — TRIAL {trial_number}")

    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=CACHE_SIZE,
    )

    start = time.perf_counter()

    for position, index in enumerate(indices, start=1):
        sample = dataset[index]
        del sample

        if position % 32 == 0 or position == len(indices):
            print(f"Loaded {position}/{len(indices)}")

    elapsed = time.perf_counter() - start
    speed = len(indices) / elapsed

    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Throughput: {speed:.2f} patches/sec")

    del dataset
    gc.collect()

    return elapsed


def main():
    print("=" * 65)
    print("CONTROLLED TIFF LOADING BENCHMARK V2")
    print("=" * 65)

    scene_ids = load_scene_ids()

    metadata_dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=CACHE_SIZE,
    )

    if len(metadata_dataset) != len(scene_ids):
        raise RuntimeError("Dataset and manifest ordering mismatch.")

    sampler = SceneBalancedSampler(
        dataset=metadata_dataset,
        epoch_size=EPOCH_SIZE,
        seed=SEED,
    )

    sampler_indices = list(iter(sampler))

    selected = select_balanced_patches(
        sampler_indices,
        scene_ids,
    )

    global_order = selected.copy()
    random.Random(SEED + 400).shuffle(global_order)

    local_order = create_local_order(selected, scene_ids)

    if Counter(global_order) != Counter(local_order):
        raise RuntimeError("Patch selections differ between strategies.")

    print("\nBENCHMARK CONFIGURATION")
    print(f"Selected patches: {len(selected)}")
    print(f"Distinct scenes: {len(set(scene_ids[i] for i in selected))}")
    print(f"Patches per scene: {PATCHES_PER_SCENE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Scene cache: {CACHE_SIZE}")

    print("\nSCENE TRANSITIONS")
    print(f"Global random: {count_transitions(global_order, scene_ids)}")
    print(f"Scene-local: {count_transitions(local_order, scene_ids)}")

    del metadata_dataset
    gc.collect()

    # Two rounds with reversed execution order.
    results = defaultdict(list)

    trials = [
        ("GLOBAL", global_order),
        ("LOCAL", local_order),
        ("LOCAL", local_order),
        ("GLOBAL", global_order),
    ]

    for label, order in trials:
        trial_number = len(results[label]) + 1

        elapsed = run_trial(
            label,
            order,
            trial_number,
        )

        results[label].append(elapsed)

    global_avg = sum(results["GLOBAL"]) / 2
    local_avg = sum(results["LOCAL"]) / 2

    global_speed = SAMPLE_SIZE / global_avg
    local_speed = SAMPLE_SIZE / local_avg

    improvement = (
        (global_avg - local_avg) / global_avg
    ) * 100

    print("\n" + "=" * 65)
    print("FINAL BENCHMARK COMPARISON")
    print("=" * 65)

    print(f"Global trial 1: {results['GLOBAL'][0]:.2f} sec")
    print(f"Global trial 2: {results['GLOBAL'][1]:.2f} sec")
    print(f"Local trial 1 : {results['LOCAL'][0]:.2f} sec")
    print(f"Local trial 2 : {results['LOCAL'][1]:.2f} sec")

    print(f"\nGlobal average: {global_avg:.2f} sec")
    print(f"Local average : {local_avg:.2f} sec")

    print(f"Global throughput: {global_speed:.2f} patches/sec")
    print(f"Local throughput : {local_speed:.2f} patches/sec")

    print(f"\nTime improvement: {improvement:.2f}%")

    if improvement > 0:
        print("Scene-local ordering was faster.")
    else:
        print("Global random ordering was faster.")

    print("\nBenchmark completed. No dataset files were modified.")


if __name__ == "__main__":
    main()