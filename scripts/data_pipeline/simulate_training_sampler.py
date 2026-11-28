from collections import defaultdict, Counter
from pathlib import Path
import math
import random

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "patch_manifest_512_stride256.csv"
)

EPOCH_SIZES = [44005, 55000, 88011]

EPOCHS = 10
BASE_SEED = 42

GROUP_PROPORTIONS = {
    "positive_oil": 0.45,
    "oil_empty": 0.10,
    "no_oil": 0.225,
    "lookalike": 0.225,
}

COVERAGE_PROPORTIONS = {
    "trace": 0.10,
    "very_low": 0.15,
    "low": 0.15,
    "moderate": 0.25,
    "high": 0.25,
    "very_high": 0.10,
}

COVERAGE_ORDER = [
    "trace",
    "very_low",
    "low",
    "moderate",
    "high",
    "very_high",
]

EXPECTED_POOL_SIZES = {
    "positive_oil": 16792,
    "oil_empty": 24270,
    "no_oil": 23471,
    "lookalike": 23478,
}


# ============================================================
# LARGEST-REMAINDER QUOTA ALLOCATION
# ============================================================

def allocate_quotas(total, proportions):
    """
    Allocate an exact integer total according to proportions.

    Uses the largest-remainder method so that:
        sum(quotas.values()) == total
    """

    raw = {
        key: total * proportion
        for key, proportion in proportions.items()
    }

    quotas = {
        key: math.floor(value)
        for key, value in raw.items()
    }

    remaining = total - sum(quotas.values())

    remainders = sorted(
        proportions.keys(),
        key=lambda key: raw[key] - quotas[key],
        reverse=True,
    )

    for key in remainders[:remaining]:
        quotas[key] += 1

    return quotas


# ============================================================
# LOAD AND VALIDATE PATCH MANIFEST
# ============================================================

def load_training_pools():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Patch manifest not found:\n{MANIFEST_PATH}"
        )

    df = pd.read_csv(
        MANIFEST_PATH,
        dtype={
            "scene_id": str,
            "patch_id": str,
            "category": str,
            "coverage_bin": str,
            "split": str,
        },
    )

    required_columns = {
        "scene_id",
        "patch_id",
        "category",
        "coverage_bin",
        "split",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    train_df = df[df["split"] == "train"].copy()

    if train_df.empty:
        raise ValueError("No training patches found.")

    if train_df["patch_id"].isna().any():
        raise ValueError("Missing patch IDs found.")

    if train_df["scene_id"].isna().any():
        raise ValueError("Missing scene IDs found.")

    if train_df["patch_id"].duplicated().any():
        raise ValueError("Duplicate patch IDs found in training manifest.")

    pools = {
    "positive_oil": defaultdict(lambda: defaultdict(list)),
    "oil_empty": defaultdict(list),
    "no_oil": defaultdict(list),
    "lookalike": defaultdict(list),
}

    for row in train_df.itertuples(index=False):

        scene_id = row.scene_id
        patch_id = row.patch_id
        category = row.category
        coverage = row.coverage_bin

        if category == "oil":

            if coverage == "empty":
                group = "oil_empty"
                pools[group][scene_id].append(patch_id)

            elif coverage in COVERAGE_ORDER:
                pools["positive_oil"][coverage][scene_id].append(
                    patch_id
                )

            else:
                raise ValueError(
                    f"Unexpected oil coverage bin: {coverage}"
                )

        elif category == "no_oil":

            if coverage != "empty":
                raise ValueError(
                    f"Unexpected no_oil coverage: {coverage}"
                )

            pools["no_oil"][scene_id].append(patch_id)

        elif category == "lookalike":

            if coverage != "empty":
                raise ValueError(
                    f"Unexpected lookalike coverage: {coverage}"
                )

            pools["lookalike"][scene_id].append(patch_id)

        else:
            raise ValueError(
                f"Unexpected category: {category}"
            )

    # Validate source pool sizes.

    actual_sizes = {
        "positive_oil": sum(
            len(patches)
            for scene_pools in pools["positive_oil"].values()
            for patches in scene_pools.values()
        ),
        "oil_empty": sum(
            len(patches)
            for patches in pools["oil_empty"].values()
        ),
        "no_oil": sum(
            len(patches)
            for patches in pools["no_oil"].values()
        ),
        "lookalike": sum(
            len(patches)
            for patches in pools["lookalike"].values()
        ),
    }

    print("\nTRAINING SOURCE POOL VALIDATION")
    print("=" * 65)

    for group, expected in EXPECTED_POOL_SIZES.items():

        actual = actual_sizes[group]

        print(
            f"{group:15s} "
            f"Expected: {expected:7,d} | "
            f"Actual: {actual:7,d}"
        )

        if actual != expected:
            raise ValueError(
                f"Pool size mismatch for {group}: "
                f"expected {expected}, got {actual}"
            )

    print("\nManifest validation: PASSED")

    return pools


# ============================================================
# SCENE-BALANCED PATCH SAMPLING
# ============================================================

def build_balanced_cycle(scene_pools, rng):
    """
    Create one complete sampling cycle.

    Properties:
    - Every available patch appears exactly once.
    - Patches are shuffled within each scene.
    - Scenes are visited in randomized round-robin order.
    - Each scene gets one patch per round while it has patches
      remaining.

    This avoids selecting patches with replacement unnecessarily.
    """

    if not scene_pools:
        return []

    shuffled_patches = {}

    for scene_id, patches in scene_pools.items():

        scene_patches = list(patches)
        rng.shuffle(scene_patches)

        shuffled_patches[scene_id] = scene_patches

    scene_order = list(shuffled_patches.keys())
    rng.shuffle(scene_order)

    max_patches_in_scene = max(
        len(patches)
        for patches in shuffled_patches.values()
    )

    cycle = []

    for round_index in range(max_patches_in_scene):

        for scene_id in scene_order:

            patches = shuffled_patches[scene_id]

            if round_index < len(patches):

                cycle.append(
                    (scene_id, patches[round_index])
                )

    return cycle


def sample_scene_balanced(scene_pools, requested_count, rng):
    """
    Sample patches using complete shuffled cycles.

    If requested_count <= available patches:
        No patch is repeated.

    If requested_count > available patches:
        Complete cycles are used first, then another shuffled
        cycle supplies only the additional required draws.

    Returns:
        selected_patch_ids
        selected_scene_counts
        available_patch_count
    """

    available_patch_count = sum(
        len(patches)
        for patches in scene_pools.values()
    )

    if available_patch_count == 0:
        if requested_count != 0:
            raise ValueError(
                "Requested samples from an empty pool."
            )

        return [], Counter(), 0

    selected_patch_ids = []
    selected_scene_counts = Counter()

    remaining = requested_count

    while remaining > 0:

        cycle = build_balanced_cycle(
            scene_pools,
            rng,
        )

        if not cycle:
            raise RuntimeError("Sampling cycle unexpectedly empty.")

        take_count = min(
            remaining,
            len(cycle),
        )

        selected = cycle[:take_count]

        for scene_id, patch_id in selected:

            selected_patch_ids.append(patch_id)
            selected_scene_counts[scene_id] += 1

        remaining -= take_count

    return (
        selected_patch_ids,
        selected_scene_counts,
        available_patch_count,
    )


# ============================================================
# SCENE CONTRIBUTION METRICS
# ============================================================

def calculate_scene_metrics(scene_pools, scene_counts):

    eligible_scenes = list(scene_pools.keys())

    all_counts = [
        scene_counts.get(scene_id, 0)
        for scene_id in eligible_scenes
    ]

    total_draws = sum(all_counts)

    represented_scenes = sum(
        count > 0
        for count in all_counts
    )

    if total_draws == 0:

        return {
            "eligible_scenes": len(eligible_scenes),
            "represented_scenes": represented_scenes,
            "top10_share_pct": 0.0,
            "max_scene_share_pct": 0.0,
            "min_draws": 0,
            "median_draws": 0.0,
            "mean_draws": 0.0,
        }

    sorted_counts = sorted(
        all_counts,
        reverse=True,
    )

    top10_count = max(
        1,
        math.ceil(len(eligible_scenes) * 0.10),
    )

    top10_draws = sum(
        sorted_counts[:top10_count]
    )

    return {
        "eligible_scenes": len(eligible_scenes),
        "represented_scenes": represented_scenes,
        "top10_share_pct": (
            top10_draws / total_draws * 100
        ),
        "max_scene_share_pct": (
            max(all_counts) / total_draws * 100
        ),
        "min_draws": min(all_counts),
        "median_draws": float(
            pd.Series(all_counts).median()
        ),
        "mean_draws": total_draws / len(all_counts),
    }


# ============================================================
# SAMPLE ONE EPOCH
# ============================================================

def simulate_epoch(pools, epoch_size, seed):

    rng = random.Random(seed)

    group_quotas = allocate_quotas(
        epoch_size,
        GROUP_PROPORTIONS,
    )

    selected_by_group = {}
    scene_counts_by_group = {}
    stratum_results = []

    # --------------------------------------------------------
    # 1. Positive oil patches, divided by coverage
    # --------------------------------------------------------

    positive_quota = group_quotas["positive_oil"]

    coverage_quotas = allocate_quotas(
        positive_quota,
        COVERAGE_PROPORTIONS,
    )

    positive_selected = []
    positive_scene_counts = Counter()

    for coverage in COVERAGE_ORDER:

        requested = coverage_quotas[coverage]

        scene_pools = pools["positive_oil"][coverage]

        selected, scene_counts, available = (
            sample_scene_balanced(
                scene_pools,
                requested,
                rng,
            )
        )

        unique_selected = len(set(selected))
        repeated = len(selected) - unique_selected

        metrics = calculate_scene_metrics(
            scene_pools,
            scene_counts,
        )

        stratum_results.append({
            "group": "positive_oil",
            "stratum": coverage,
            "requested": requested,
            "available": available,
            "unique_selected": unique_selected,
            "repeated": repeated,
            "repeat_pct": (
                repeated / requested * 100
                if requested else 0.0
            ),
            **metrics,
        })

        positive_selected.extend(selected)
        positive_scene_counts.update(scene_counts)

    selected_by_group["positive_oil"] = positive_selected
    scene_counts_by_group["positive_oil"] = positive_scene_counts

    # --------------------------------------------------------
    # 2. Remaining groups
    # --------------------------------------------------------

    other_groups = [
        "oil_empty",
        "no_oil",
        "lookalike",
    ]

    for group in other_groups:

        requested = group_quotas[group]

        scene_pools = pools[group]

        selected, scene_counts, available = (
            sample_scene_balanced(
                scene_pools,
                requested,
                rng,
            )
        )

        unique_selected = len(set(selected))
        repeated = len(selected) - unique_selected

        metrics = calculate_scene_metrics(
            scene_pools,
            scene_counts,
        )

        stratum_results.append({
            "group": group,
            "stratum": "empty",
            "requested": requested,
            "available": available,
            "unique_selected": unique_selected,
            "repeated": repeated,
            "repeat_pct": (
                repeated / requested * 100
                if requested else 0.0
            ),
            **metrics,
        })

        selected_by_group[group] = selected
        scene_counts_by_group[group] = scene_counts

    # --------------------------------------------------------
    # 3. Overall epoch statistics
    # --------------------------------------------------------

    all_selected = []

    for selected in selected_by_group.values():
        all_selected.extend(selected)

    total_draws = len(all_selected)
    unique_total = len(set(all_selected))
    repeated_total = total_draws - unique_total

    if total_draws != epoch_size:
        raise RuntimeError(
            f"Epoch size mismatch: expected {epoch_size}, "
            f"got {total_draws}"
        )

    if unique_total > total_draws:
        raise RuntimeError("Invalid unique patch count.")

    # Verify that no patch was selected across two groups.
    group_patch_sets = {
        group: set(selected)
        for group, selected in selected_by_group.items()
    }

    group_names = list(group_patch_sets.keys())

    for i in range(len(group_names)):

        for j in range(i + 1, len(group_names)):

            overlap = (
                group_patch_sets[group_names[i]]
                & group_patch_sets[group_names[j]]
            )

            if overlap:
                raise RuntimeError(
                    "Patch overlap detected between groups."
                )

    return {
        "epoch_size": epoch_size,
        "total_draws": total_draws,
        "unique_patches": unique_total,
        "repeated_draws": repeated_total,
        "repeat_pct": repeated_total / total_draws * 100,
        "group_quotas": group_quotas,
        "coverage_quotas": coverage_quotas,
        "selected_by_group": selected_by_group,
        "scene_counts_by_group": scene_counts_by_group,
        "stratum_results": stratum_results,
    }


# ============================================================
# RUN AND REPORT
# ============================================================

def print_epoch_size_summary(pools, epoch_size):

    print("\n")
    print("#" * 78)
    print(f"EPOCH SIZE: {epoch_size:,}")
    print("#" * 78)

    epoch_results = []

    for epoch in range(EPOCHS):

        seed = BASE_SEED + epoch

        result = simulate_epoch(
            pools,
            epoch_size,
            seed,
        )

        epoch_results.append(result)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Unique: {result['unique_patches']:7,d} | "
            f"Repeated: {result['repeated_draws']:7,d} | "
            f"Repeat: {result['repeat_pct']:6.2f}%"
        )

    # --------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------

    avg_unique = sum(
        result["unique_patches"]
        for result in epoch_results
    ) / EPOCHS

    avg_repeated = sum(
        result["repeated_draws"]
        for result in epoch_results
    ) / EPOCHS

    avg_repeat_pct = sum(
        result["repeat_pct"]
        for result in epoch_results
    ) / EPOCHS

    print("\nOVERALL EPOCH SUMMARY")
    print("-" * 78)

    print(f"Epoch size                  : {epoch_size:,}")
    print(f"Simulated epochs             : {EPOCHS}")
    print(f"Average unique patches       : {avg_unique:,.1f}")
    print(f"Average repeated draws       : {avg_repeated:,.1f}")
    print(f"Average repetition           : {avg_repeat_pct:.2f}%")

    # --------------------------------------------------------
    # Group quotas
    # --------------------------------------------------------

    print("\nGROUP QUOTAS")
    print("-" * 78)

    group_quotas = epoch_results[0]["group_quotas"]

    for group, quota in group_quotas.items():

        print(
            f"{group:15s} "
            f"{quota:8,d} "
            f"({quota / epoch_size * 100:6.2f}%)"
        )

    # --------------------------------------------------------
    # Coverage quotas
    # --------------------------------------------------------

    print("\nPOSITIVE OIL COVERAGE QUOTAS")
    print("-" * 78)

    coverage_quotas = epoch_results[0]["coverage_quotas"]

    for coverage in COVERAGE_ORDER:

        quota = coverage_quotas[coverage]

        print(
            f"{coverage:15s} "
            f"{quota:8,d} "
            f"({quota / group_quotas['positive_oil'] * 100:6.2f}%)"
        )

    # --------------------------------------------------------
    # Average stratum statistics across epochs
    # --------------------------------------------------------

    print("\nSTRATUM REPETITION AND SCENE CONTRIBUTION")
    print("-" * 110)

    header = (
        f"{'Group / Stratum':22s}"
        f"{'Requested':>11s}"
        f"{'Available':>11s}"
        f"{'Unique':>11s}"
        f"{'Repeated':>11s}"
        f"{'Repeat %':>10s}"
        f"{'Scenes':>9s}"
        f"{'Top 10%':>10s}"
    )

    print(header)
    print("-" * 110)

    first_results = epoch_results[0]["stratum_results"]

    for index, first in enumerate(first_results):

        repeated_avg = sum(
            result["stratum_results"][index]["repeated"]
            for result in epoch_results
        ) / EPOCHS

        unique_avg = sum(
            result["stratum_results"][index]["unique_selected"]
            for result in epoch_results
        ) / EPOCHS

        repeat_pct_avg = sum(
            result["stratum_results"][index]["repeat_pct"]
            for result in epoch_results
        ) / EPOCHS

        top10_avg = sum(
            result["stratum_results"][index]["top10_share_pct"]
            for result in epoch_results
        ) / EPOCHS

        scenes = first["eligible_scenes"]

        label = (
            f"{first['group']}/{first['stratum']}"
        )

        print(
            f"{label:22s}"
            f"{first['requested']:11,d}"
            f"{first['available']:11,d}"
            f"{unique_avg:11,.1f}"
            f"{repeated_avg:11,.1f}"
            f"{repeat_pct_avg:9.2f}%"
            f"{scenes:9,d}"
            f"{top10_avg:9.2f}%"
        )

    # --------------------------------------------------------
    # Combined scene contribution
    # --------------------------------------------------------

    print("\nCOMBINED SCENE CONTRIBUTION")
    print("-" * 78)

    for group in [
        "positive_oil",
        "oil_empty",
        "no_oil",
        "lookalike",
    ]:

        metrics_per_epoch = []

        for result in epoch_results:

            if group == "positive_oil":

                combined_pools = {}

                for coverage in COVERAGE_ORDER:

                    for scene_id, patches in (
                        pools["positive_oil"][coverage].items()
                    ):

                        combined_pools.setdefault(
                            scene_id,
                            [],
                        ).extend(patches)

            else:
                combined_pools = pools[group]

            metrics = calculate_scene_metrics(
                combined_pools,
                result["scene_counts_by_group"][group],
            )

            metrics_per_epoch.append(metrics)

        avg_top10 = sum(
            metrics["top10_share_pct"]
            for metrics in metrics_per_epoch
        ) / EPOCHS

        avg_max_share = sum(
            metrics["max_scene_share_pct"]
            for metrics in metrics_per_epoch
        ) / EPOCHS

        avg_represented = sum(
            metrics["represented_scenes"]
            for metrics in metrics_per_epoch
        ) / EPOCHS

        eligible = metrics_per_epoch[0]["eligible_scenes"]

        print(
            f"{group:15s} | "
            f"Scenes represented: {avg_represented:7.1f}/"
            f"{eligible:<5d} | "
            f"Top 10% contribution: {avg_top10:6.2f}% | "
            f"Max scene share: {avg_max_share:6.2f}%"
        )

    return {
        "epoch_size": epoch_size,
        "avg_unique": avg_unique,
        "avg_repeated": avg_repeated,
        "avg_repeat_pct": avg_repeat_pct,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("SCENE-BALANCED HYBRID TRAINING SAMPLER SIMULATION")
    print("=" * 78)

    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Epochs per configuration: {EPOCHS}")
    print(f"Base seed: {BASE_SEED}")

    pools = load_training_pools()

    summaries = []

    for epoch_size in EPOCH_SIZES:

        summary = print_epoch_size_summary(
            pools,
            epoch_size,
        )

        summaries.append(summary)

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n")
    print("=" * 78)
    print("FINAL EPOCH SIZE COMPARISON")
    print("=" * 78)

    print(
        f"{'Epoch Size':>13s}"
        f"{'Unique Patches':>18s}"
        f"{'Repeated Draws':>18s}"
        f"{'Repetition':>14s}"
    )

    print("-" * 65)

    for summary in summaries:

        print(
            f"{summary['epoch_size']:13,d}"
            f"{summary['avg_unique']:18,.1f}"
            f"{summary['avg_repeated']:18,.1f}"
            f"{summary['avg_repeat_pct']:13.2f}%"
        )

    print("\nSIMULATION COMPLETED")
    print("No TIFF images were read.")
    print("No manifests or dataset files were modified.")


if __name__ == "__main__":
    main()