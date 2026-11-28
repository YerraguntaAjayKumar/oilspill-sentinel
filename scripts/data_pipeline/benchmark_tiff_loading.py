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
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "patch_manifest_512_stride256.csv"
)

EPOCH_SIZE = 44005
BATCH_SIZE = 8
CACHE_SIZE = 2
SAMPLE_SIZE = 128
SEED = 42


def load_training_scene_ids():
    """Read scene IDs in the same order as the training patch manifest."""

    scene_ids = []

    with PATCH_MANIFEST.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == "train":
                scene_ids.append(row["scene_id"])

    return scene_ids


def create_scene_local_order(indices, scene_ids):
    """Group selected patches by scene and split them into batches of 8."""

    scene_groups = defaultdict(list)

    for index in indices:
        scene_id = scene_ids[index]
        scene_groups[scene_id].append(index)

    rng = random.Random(SEED + 100)

    batches = []

    for scene_indices in scene_groups.values():
        rng.shuffle(scene_indices)

        for start in range(0, len(scene_indices), BATCH_SIZE):
            batches.append(scene_indices[start:start + BATCH_SIZE])

    rng.shuffle(batches)

    return [index for batch in batches for index in batch]


def calculate_scene_transitions(indices, scene_ids):
    transitions = 0

    for previous, current in zip(indices, indices[1:]):
        if scene_ids[previous] != scene_ids[current]:
            transitions += 1

    return transitions


def run_benchmark(label, indices):
    """Load patches sequentially and measure actual loading time."""

    print("\n" + "=" * 65)
    print(f"{label}")
    print("=" * 65)

    # A fresh dataset ensures its in-memory scene cache starts empty.
    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=CACHE_SIZE,
    )

    start_time = time.perf_counter()

    for position, index in enumerate(indices, start=1):
        sample = dataset[index]

        # Do not accumulate loaded tensors in memory.
        del sample

        if position % 16 == 0 or position == len(indices):
            print(f"Loaded {position}/{len(indices)} patches")

    elapsed = time.perf_counter() - start_time
    throughput = len(indices) / elapsed

    print(f"\nPatches loaded : {len(indices)}")
    print(f"Elapsed time   : {elapsed:.2f} seconds")
    print(f"Throughput     : {throughput:.2f} patches/second")

    del dataset
    gc.collect()

    return elapsed, throughput


def main():
    print("=" * 65)
    print("ACTUAL TIFF LOADING PERFORMANCE BENCHMARK")
    print("=" * 65)

    if not PATCH_MANIFEST.exists():
        raise FileNotFoundError(
            f"Patch manifest not found: {PATCH_MANIFEST}"
        )

    scene_ids = load_training_scene_ids()

    print(f"\nTraining patches in manifest: {len(scene_ids)}")

    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=CACHE_SIZE,
    )

    if len(dataset) != len(scene_ids):
        raise RuntimeError(
            "Dataset and manifest ordering/count mismatch. "
            f"Dataset={len(dataset)}, Manifest={len(scene_ids)}"
        )

    # Generate one sampler epoch. Both strategies use the same selection.
    sampler = SceneBalancedSampler(
        dataset=dataset,
        epoch_size=EPOCH_SIZE,
        seed=SEED,
    )

    selected_indices = list(iter(sampler))

    if len(selected_indices) < SAMPLE_SIZE:
        raise RuntimeError("Not enough selected patches for benchmark.")

    selected_indices = selected_indices[:SAMPLE_SIZE]

    # Strategy A: globally randomized order.
    global_order = selected_indices.copy()
    random.Random(SEED + 1).shuffle(global_order)

    # Strategy B: same patches, grouped into scene-local batches.
    local_order = create_scene_local_order(
        selected_indices,
        scene_ids,
    )

    if Counter(global_order) != Counter(local_order):
        raise RuntimeError(
            "The two strategies do not contain identical patch selections."
        )

    print("\nBENCHMARK CONFIGURATION")
    print(f"Selected patches : {SAMPLE_SIZE}")
    print(f"Distinct scenes  : {len(set(scene_ids[i] for i in selected_indices))}")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Scene cache      : {CACHE_SIZE}")

    global_transitions = calculate_scene_transitions(
        global_order,
        scene_ids,
    )

    local_transitions = calculate_scene_transitions(
        local_order,
        scene_ids,
    )

    print("\nSCENE TRANSITIONS")
    print(f"Global random : {global_transitions}")
    print(f"Scene-local   : {local_transitions}")

    # Release the metadata dataset before creating benchmark datasets.
    del dataset
    gc.collect()

    global_time, global_speed = run_benchmark(
        "STRATEGY A: GLOBAL RANDOM ORDER",
        global_order,
    )

    local_time, local_speed = run_benchmark(
        "STRATEGY B: SCENE-LOCAL ORDER",
        local_order,
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(f"Global random time : {global_time:.2f} seconds")
    print(f"Scene-local time   : {local_time:.2f} seconds")

    print(f"Global throughput : {global_speed:.2f} patches/sec")
    print(f"Local throughput  : {local_speed:.2f} patches/sec")

    if local_time > 0:
        improvement = (
            (global_time - local_time) / global_time
        ) * 100

        print(f"\nTime improvement : {improvement:.2f}%")

        if improvement > 0:
            print("Scene-local ordering was faster in this benchmark.")
        elif improvement < 0:
            print("Global random ordering was faster in this benchmark.")
        else:
            print("Both strategies had approximately equal loading time.")

    print("\nNOTE:")
    print(
        "Windows may cache previously read TIFF files. "
        "Treat this first comparison as a pilot, not a definitive "
        "throughput measurement."
    )


if __name__ == "__main__":
    main()