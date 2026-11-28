from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
import math
import random

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "data" / "manifests"
    / "patch_manifest_512_stride256.csv"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "sampler_exposure_audit_44005_10epochs"
)

EPOCH_SIZE = 44005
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

COVERAGE_ORDER = list(COVERAGE_PROPORTIONS)

EXPECTED_POOLS = {
    "positive_oil": 16792,
    "oil_empty": 24270,
    "no_oil": 23471,
    "lookalike": 23478,
}


# ============================================================
# QUOTA ALLOCATION
# ============================================================

def allocate_quotas(total, proportions):

    raw = {
        key: total * value
        for key, value in proportions.items()
    }

    quotas = {
        key: math.floor(value)
        for key, value in raw.items()
    }

    remaining = total - sum(quotas.values())

    order = sorted(
        proportions,
        key=lambda key: raw[key] - quotas[key],
        reverse=True,
    )

    for key in order[:remaining]:
        quotas[key] += 1

    return quotas


# ============================================================
# LOAD TRAINING PATCHES
# ============================================================

def load_pools():

    df = pd.read_csv(
        MANIFEST,
        dtype={
            "scene_id": str,
            "patch_id": str,
            "category": str,
            "coverage_bin": str,
            "split": str,
        },
    )

    required = {
        "scene_id",
        "patch_id",
        "category",
        "coverage_bin",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[df["split"] == "train"].copy()

    if df["patch_id"].duplicated().any():
        raise ValueError("Duplicate training patch IDs found.")

    pools = {
        "positive_oil": defaultdict(
            lambda: defaultdict(list)
        ),
        "oil_empty": defaultdict(list),
        "no_oil": defaultdict(list),
        "lookalike": defaultdict(list),
    }

    metadata = {}

    for row in df.itertuples(index=False):

        scene = row.scene_id
        patch = row.patch_id
        category = row.category
        coverage = row.coverage_bin

        if category == "oil":

            if coverage == "empty":
                group = "oil_empty"
                pools[group][scene].append(patch)

            elif coverage in COVERAGE_ORDER:
                group = "positive_oil"
                pools[group][coverage][scene].append(patch)

            else:
                raise ValueError(
                    f"Unexpected oil coverage: {coverage}"
                )

        elif category in ("no_oil", "lookalike"):

            if coverage != "empty":
                raise ValueError(
                    f"Unexpected coverage for {category}: {coverage}"
                )

            group = category
            pools[group][scene].append(patch)

        else:
            raise ValueError(f"Unexpected category: {category}")

        metadata[patch] = {
            "scene_id": scene,
            "category": category,
            "coverage_bin": coverage,
            "group": group,
        }

    actual = {
        "positive_oil": sum(
            len(patches)
            for scenes in pools["positive_oil"].values()
            for patches in scenes.values()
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

    print("\nSOURCE POOL VALIDATION")
    print("-" * 60)

    for group, expected in EXPECTED_POOLS.items():

        print(
            f"{group:15s} "
            f"Expected={expected:7,d} "
            f"Actual={actual[group]:7,d}"
        )

        if actual[group] != expected:
            raise ValueError(f"Pool mismatch: {group}")

    if len(metadata) != 88011:
        raise ValueError(
            f"Expected 88,011 training patches, got {len(metadata)}"
        )

    print("Validation PASSED")

    return pools, metadata


# ============================================================
# SAME SCENE-BALANCED SAMPLING ALGORITHM
# ============================================================

def build_balanced_cycle(scene_pools, rng):

    shuffled = {}

    for scene, patches in scene_pools.items():

        items = list(patches)
        rng.shuffle(items)
        shuffled[scene] = items

    scene_order = list(shuffled)
    rng.shuffle(scene_order)

    max_length = max(
        len(items)
        for items in shuffled.values()
    )

    cycle = []

    for index in range(max_length):

        for scene in scene_order:

            if index < len(shuffled[scene]):

                cycle.append(
                    (scene, shuffled[scene][index])
                )

    return cycle


def sample_scene_balanced(scene_pools, requested, rng):

    available = sum(
        len(items)
        for items in scene_pools.values()
    )

    selected = []
    scene_counts = Counter()

    remaining = requested

    while remaining > 0:

        cycle = build_balanced_cycle(
            scene_pools,
            rng,
        )

        if not cycle:
            raise RuntimeError("Empty sampling cycle.")

        chosen = cycle[:remaining]

        for scene, patch in chosen:

            selected.append(patch)
            scene_counts[scene] += 1

        remaining -= len(chosen)

    return selected, scene_counts, available


# ============================================================
# SCENE METRICS
# ============================================================

def scene_metrics(scene_pools, scene_counts):

    scenes = list(scene_pools)

    counts = [
        scene_counts.get(scene, 0)
        for scene in scenes
    ]

    total = sum(counts)

    represented = sum(
        value > 0 for value in counts
    )

    if total == 0:
        return {
            "eligible_scenes": len(scenes),
            "represented_scenes": represented,
            "top10_share_pct": 0.0,
            "max_scene_share_pct": 0.0,
        }

    ordered = sorted(counts, reverse=True)

    top_n = max(1, math.ceil(len(scenes) * 0.10))

    return {
        "eligible_scenes": len(scenes),
        "represented_scenes": represented,
        "top10_share_pct": (
            sum(ordered[:top_n]) / total * 100
        ),
        "max_scene_share_pct": (
            max(counts) / total * 100
        ),
    }


def average_jaccard(epoch_sets):

    scores = []

    for first, second in combinations(epoch_sets, 2):

        union = first | second

        if union:
            scores.append(
                len(first & second) / len(union)
            )

    return (
        sum(scores) / len(scores)
        if scores else 0.0
    )


# ============================================================
# RUN ONE EPOCH
# ============================================================

def run_epoch(pools, seed):

    rng = random.Random(seed)

    group_quotas = allocate_quotas(
        EPOCH_SIZE,
        GROUP_PROPORTIONS,
    )

    coverage_quotas = allocate_quotas(
        group_quotas["positive_oil"],
        COVERAGE_PROPORTIONS,
    )

    selected = {}
    scene_counts = {}

    # Positive oil coverage groups
    for coverage in COVERAGE_ORDER:

        key = f"positive_oil/{coverage}"

        patches, scenes, available = sample_scene_balanced(
            pools["positive_oil"][coverage],
            coverage_quotas[coverage],
            rng,
        )

        selected[key] = patches
        scene_counts[key] = scenes

    # Other groups
    for group in ("oil_empty", "no_oil", "lookalike"):

        key = f"{group}/empty"

        patches, scenes, available = sample_scene_balanced(
            pools[group],
            group_quotas[group],
            rng,
        )

        selected[key] = patches
        scene_counts[key] = scenes

    all_draws = [
        patch
        for patches in selected.values()
        for patch in patches
    ]

    if len(all_draws) != EPOCH_SIZE:
        raise RuntimeError("Epoch size mismatch.")

    # No patch should belong to two different strata.
    sets = [
        set(patches)
        for patches in selected.values()
    ]

    for first, second in combinations(sets, 2):

        if first & second:
            raise RuntimeError(
                "Patch overlap across sampling strata."
            )

    return selected, scene_counts, all_draws


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("=" * 75)
    print("10-EPOCH CROSS-EPOCH PATCH EXPOSURE AUDIT")
    print("=" * 75)

    print(f"Epoch size: {EPOCH_SIZE:,}")
    print(f"Epochs: {EPOCHS}")
    print(f"Seeds: {BASE_SEED} to {BASE_SEED + EPOCHS - 1}")

    pools, metadata = load_pools()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Patch exposure counts
    total_patch_draws = Counter()
    patch_epoch_counts = Counter()
    patch_max_epoch_draws = Counter()

    # Stratum exposure
    stratum_draws = Counter()
    stratum_epoch_sets = defaultdict(list)
    stratum_scene_counts = defaultdict(Counter)
    stratum_epoch_scene_counts = defaultdict(list)

    # Group exposure
    group_epoch_sets = defaultdict(list)
    group_scene_counts = defaultdict(Counter)
    group_epoch_scene_counts = defaultdict(list)

    # Epoch summaries
    epoch_rows = []

    previously_seen = set()

    # --------------------------------------------------------
    # Ten epochs
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        selected, scene_counts, all_draws = run_epoch(
            pools,
            BASE_SEED + epoch,
        )

        epoch_patch_counts = Counter(all_draws)

        epoch_unique = set(all_draws)

        new_patches = epoch_unique - previously_seen

        previously_seen.update(epoch_unique)

        for patch, count in epoch_patch_counts.items():

            total_patch_draws[patch] += count
            patch_epoch_counts[patch] += 1

            patch_max_epoch_draws[patch] = max(
                patch_max_epoch_draws[patch],
                count,
            )

        # Stratum-level exposure
        for key, patches in selected.items():

            patch_set = set(patches)

            stratum_epoch_sets[key].append(patch_set)

            stratum_draws[key] += len(patches)

            stratum_scene_counts[key].update(
                scene_counts[key]
            )

            stratum_epoch_scene_counts[key].append(
                scene_counts[key]
            )

        # Combined group exposure
        for group in (
            "positive_oil",
            "oil_empty",
            "no_oil",
            "lookalike",
        ):

            if group == "positive_oil":

                keys = [
                    f"positive_oil/{coverage}"
                    for coverage in COVERAGE_ORDER
                ]

            else:
                keys = [f"{group}/empty"]

            group_set = set()
            group_scenes = Counter()

            for key in keys:

                group_set.update(set(selected[key]))
                group_scenes.update(scene_counts[key])

            group_epoch_sets[group].append(group_set)

            group_scene_counts[group].update(
                group_scenes
            )

            group_epoch_scene_counts[group].append(
                group_scenes
            )

        repeats = len(all_draws) - len(epoch_unique)

        epoch_rows.append({
            "epoch": epoch + 1,
            "seed": BASE_SEED + epoch,
            "total_draws": len(all_draws),
            "unique_patches": len(epoch_unique),
            "repeated_draws": repeats,
            "new_patches": len(new_patches),
            "cumulative_unique_patches": len(previously_seen),
        })

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Unique={len(epoch_unique):7,d} | "
            f"Repeated={repeats:6,d} | "
            f"New patches={len(new_patches):7,d} | "
            f"Cumulative={len(previously_seen):7,d}"
        )

    # --------------------------------------------------------
    # PATCH-LEVEL EXPOSURE REPORT
    # --------------------------------------------------------

    patch_rows = []

    for patch, info in metadata.items():

        patch_rows.append({
            "patch_id": patch,
            "scene_id": info["scene_id"],
            "category": info["category"],
            "coverage_bin": info["coverage_bin"],
            "group": info["group"],
            "epochs_selected": patch_epoch_counts[patch],
            "total_draws": total_patch_draws[patch],
            "max_draws_in_one_epoch": patch_max_epoch_draws[patch],
            "repeat_draws_within_epochs": (
                total_patch_draws[patch]
                - patch_epoch_counts[patch]
            ),
        })

    patch_df = pd.DataFrame(patch_rows)

    patch_df.to_csv(
        OUTPUT_DIR / "patch_exposure.csv",
        index=False,
    )

    # --------------------------------------------------------
    # EPOCH SUMMARY
    # --------------------------------------------------------

    epoch_df = pd.DataFrame(epoch_rows)

    epoch_df.to_csv(
        OUTPUT_DIR / "epoch_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # STRATUM SUMMARY
    # --------------------------------------------------------

    stratum_rows = []

    for key, epoch_sets in stratum_epoch_sets.items():

        group, coverage = key.split("/", 1)

        if group == "positive_oil":
            scene_pools = pools[group][coverage]
            requested = allocate_quotas(
                allocate_quotas(
                    EPOCH_SIZE,
                    GROUP_PROPORTIONS,
                )["positive_oil"],
                COVERAGE_PROPORTIONS,
            )[coverage]

        else:
            scene_pools = pools[group]
            requested = allocate_quotas(
                EPOCH_SIZE,
                GROUP_PROPORTIONS,
            )[group]

        available = sum(
            len(patches)
            for patches in scene_pools.values()
        )

        seen = set().union(*epoch_sets)

        per_epoch_unique = [
            len(items)
            for items in epoch_sets
        ]

        scene_reports = [
            scene_metrics(scene_pools, counts)
            for counts in stratum_epoch_scene_counts[key]
        ]

        stratum_rows.append({
            "group": group,
            "stratum": coverage,
            "requested_per_epoch": requested,
            "available_patches": available,
            "unique_patches_seen_10_epochs": len(seen),
            "patch_coverage_pct": len(seen) / available * 100,
            "total_draws_10_epochs": stratum_draws[key],
            "mean_unique_per_epoch": (
                sum(per_epoch_unique) / EPOCHS
            ),
            "mean_pairwise_jaccard": average_jaccard(
                epoch_sets
            ),
            "eligible_scenes": scene_reports[0]["eligible_scenes"],
            "mean_represented_scenes": sum(
                item["represented_scenes"]
                for item in scene_reports
            ) / EPOCHS,
            "mean_top10_scene_share_pct": sum(
                item["top10_share_pct"]
                for item in scene_reports
            ) / EPOCHS,
        })

    stratum_df = pd.DataFrame(stratum_rows)

    stratum_df.to_csv(
        OUTPUT_DIR / "stratum_exposure_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # GROUP SUMMARY
    # --------------------------------------------------------

    group_rows = []

    for group, epoch_sets in group_epoch_sets.items():

        seen = set().union(*epoch_sets)

        if group == "positive_oil":

            scene_pools = {}

            for coverage in COVERAGE_ORDER:

                for scene, patches in (
                    pools[group][coverage].items()
                ):

                    scene_pools.setdefault(
                        scene,
                        [],
                    ).extend(patches)

        else:
            scene_pools = pools[group]

        available = sum(
            len(patches)
            for patches in scene_pools.values()
        )

        reports = [
            scene_metrics(scene_pools, counts)
            for counts in group_epoch_scene_counts[group]
        ]

        group_rows.append({
            "group": group,
            "available_patches": available,
            "unique_patches_seen_10_epochs": len(seen),
            "patch_coverage_pct": len(seen) / available * 100,
            "total_draws_10_epochs": sum(
                len(items)
                for items in epoch_sets
            ),
            "mean_unique_patches_per_epoch": sum(
                len(items)
                for items in epoch_sets
            ) / EPOCHS,
            "mean_pairwise_jaccard": average_jaccard(
                epoch_sets
            ),
            "eligible_scenes": reports[0]["eligible_scenes"],
            "mean_represented_scenes": sum(
                item["represented_scenes"]
                for item in reports
            ) / EPOCHS,
            "mean_top10_scene_share_pct": sum(
                item["top10_share_pct"]
                for item in reports
            ) / EPOCHS,
        })

    group_df = pd.DataFrame(group_rows)

    group_df.to_csv(
        OUTPUT_DIR / "group_exposure_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SCENE-LEVEL EXPOSURE
    # --------------------------------------------------------

    scene_rows = []

    for group, epoch_scene_list in group_epoch_scene_counts.items():

        if group == "positive_oil":

            scenes = set()

            for coverage in COVERAGE_ORDER:
                scenes.update(
                    pools[group][coverage].keys()
                )

        else:
            scenes = set(pools[group].keys())

        for scene in sorted(scenes):

            draws_per_epoch = [
                counts.get(scene, 0)
                for counts in epoch_scene_list
            ]

            scene_rows.append({
                "group": group,
                "scene_id": scene,
                "epochs_represented": sum(
                    value > 0
                    for value in draws_per_epoch
                ),
                "total_draws_10_epochs": sum(
                    draws_per_epoch
                ),
                "mean_draws_per_epoch": (
                    sum(draws_per_epoch) / EPOCHS
                ),
                "min_draws_per_epoch": min(draws_per_epoch),
                "max_draws_per_epoch": max(draws_per_epoch),
            })

    scene_df = pd.DataFrame(scene_rows)

    scene_df.to_csv(
        OUTPUT_DIR / "scene_exposure_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)
    print("CROSS-EPOCH EXPOSURE RESULTS")
    print("=" * 75)

    total_available = len(metadata)
    total_seen = len(previously_seen)

    print(f"Available training patches : {total_available:,}")
    print(f"Distinct patches encountered: {total_seen:,}")
    print(
        f"Overall patch coverage      : "
        f"{total_seen / total_available * 100:.2f}%"
    )

    print("\nPATCH EXPOSURE FREQUENCY")
    print("-" * 65)

    exposure_histogram = Counter(
        patch_epoch_counts.values()
    )

    for epochs_selected in range(1, EPOCHS + 1):

        count = exposure_histogram.get(
            epochs_selected,
            0,
        )

        print(
            f"Selected in {epochs_selected:2d} epochs: "
            f"{count:7,d} patches"
        )

    never_selected = (
        total_available - total_seen
    )

    print(f"Never selected: {never_selected:,} patches")

    print("\nGROUP EXPOSURE")
    print("-" * 100)

    print(
        f"{'Group':15s}"
        f"{'Available':>12s}"
        f"{'Seen':>12s}"
        f"{'Coverage':>11s}"
        f"{'Mean Jaccard':>15s}"
        f"{'Top 10% scene':>16s}"
    )

    for row in group_rows:

        print(
            f"{row['group']:15s}"
            f"{row['available_patches']:12,d}"
            f"{row['unique_patches_seen_10_epochs']:12,d}"
            f"{row['patch_coverage_pct']:10.2f}%"
            f"{row['mean_pairwise_jaccard']:14.4f}"
            f"{row['mean_top10_scene_share_pct']:15.2f}%"
        )

    print("\nSTRATUM EXPOSURE")
    print("-" * 100)

    for row in stratum_rows:

        print(
            f"{row['group']:15s} "
            f"{row['stratum']:12s} | "
            f"Available={row['available_patches']:6,d} | "
            f"Seen={row['unique_patches_seen_10_epochs']:6,d} | "
            f"Coverage={row['patch_coverage_pct']:6.2f}% | "
            f"Jaccard={row['mean_pairwise_jaccard']:.4f}"
        )

    print("\nOUTPUT FILES")
    print("-" * 65)

    for filename in [
        "patch_exposure.csv",
        "epoch_summary.csv",
        "stratum_exposure_summary.csv",
        "group_exposure_summary.csv",
        "scene_exposure_summary.csv",
    ]:

        print(OUTPUT_DIR / filename)

    print("\nAUDIT COMPLETED")
    print("No TIFF images were read.")
    print("No source manifests or datasets were modified.")


if __name__ == "__main__":
    main()