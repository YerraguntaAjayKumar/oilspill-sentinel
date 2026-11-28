import argparse
import csv
import random
import sys
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "manifests" / "modeling_manifest.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "manifests" / "scene_split_manifest.csv"
)

SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


def read_manifest(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    if not columns:
        raise ValueError("Input manifest is empty or has no header.")

    return rows, columns


def allocate_counts(total):
    """Allocate an exact scene count using largest-remainder rounding."""
    raw = {
        name: total * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    counts = {
        name: int(value)
        for name, value in raw.items()
    }

    remaining = total - sum(counts.values())

    order = sorted(
        raw,
        key=lambda name: raw[name] - counts[name],
        reverse=True,
    )

    for name in order[:remaining]:
        counts[name] += 1

    return counts


def make_stratum(row):
    category = row["category"].strip().lower()

    if category == "oil":
        coverage = row.get("coverage_bin", "").strip()

        if not coverage:
            raise ValueError(
                f"Oil scene {row['scene_id']} has no coverage_bin."
            )

        return ("oil", coverage)

    if category in {"no_oil", "lookalike"}:
        return (category, category)

    raise ValueError(
        f"Unexpected category '{category}' in scene {row['scene_id']}."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Create reproducible scene-level train/validation/test splits."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    if args.output.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {args.output}\n"
            "Use --force only if you intentionally want to replace it."
        )

    rows, columns = read_manifest(args.input)

    required = {
        "scene_id",
        "category",
        "coverage_bin",
        "modeling_eligible",
        "image_path",
        "mask_path",
    }

    missing = required - set(columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    eligible = [
        row for row in rows
        if row["modeling_eligible"].strip().lower() == "true"
    ]

    if len(eligible) != 2567:
        raise ValueError(
            f"Expected 2567 eligible scenes, found {len(eligible)}."
        )

    scene_ids = [row["scene_id"] for row in eligible]

    if len(scene_ids) != len(set(scene_ids)):
        raise ValueError("Duplicate scene IDs found.")

    # Every original scene is assigned to exactly one stratum.
    strata = defaultdict(list)

    for row in eligible:
        strata[make_stratum(row)].append(row)

    rng = random.Random(args.seed)

    assigned = {}
    stratum_summary = []

    # Split independently inside each stratum.
    for stratum in sorted(strata):
        members = strata[stratum][:]
        rng.shuffle(members)

        counts = allocate_counts(len(members))

        start = 0

        for split_name in ("train", "validation", "test"):
            end = start + counts[split_name]

            for row in members[start:end]:
                scene_id = row["scene_id"]

                if scene_id in assigned:
                    raise ValueError(
                        f"Scene assigned more than once: {scene_id}"
                    )

                assigned[scene_id] = split_name

            start = end

        stratum_summary.append({
            "category": stratum[0],
            "coverage_bin": stratum[1],
            "total": len(members),
            **counts,
        })

    # Confirm every eligible scene received exactly one assignment.
    if set(assigned) != set(scene_ids):
        raise ValueError("Some eligible scenes were not assigned.")

    # Check image paths, mask paths and duplicate-group leakage.
    group_splits = defaultdict(set)

    for row in eligible:
        scene_id = row["scene_id"]
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        duplicate_group = row.get("duplicate_group", "").strip()

        group_id = duplicate_group if duplicate_group else scene_id
        group_splits[group_id].add(assigned[scene_id])

    leaking_groups = {
        group: splits
        for group, splits in group_splits.items()
        if len(splits) > 1
    }

    if leaking_groups:
        raise ValueError(
            f"Duplicate groups span multiple splits: {leaking_groups}"
        )

    output_columns = list(columns)

    if "split" not in output_columns:
        output_columns.append("split")

    output_rows = []

    for row in rows:
        new_row = dict(row)

        if row["modeling_eligible"].strip().lower() == "true":
            new_row["split"] = assigned[row["scene_id"]]
        else:
            new_row["split"] = "excluded"

        output_rows.append(new_row)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=output_columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(output_rows)

    # Report final scene counts.
    split_counts = Counter(assigned.values())
    category_counts = defaultdict(Counter)
    coverage_counts = defaultdict(Counter)

    for row in eligible:
        split_name = assigned[row["scene_id"]]
        category = row["category"].strip().lower()

        category_counts[category][split_name] += 1

        if category == "oil":
            coverage_counts[row["coverage_bin"].strip()][split_name] += 1

    print("\nSCENE-LEVEL SPLIT CREATED")
    print("=" * 65)
    print(f"Eligible scenes : {len(eligible)}")
    print(f"Random seed     : {args.seed}")
    print("Split ratios    : 70% / 15% / 15%")

    print("\nOVERALL SPLIT")
    for name in ("train", "validation", "test"):
        count = split_counts[name]
        percentage = count / len(eligible) * 100
        print(f"{name:12}: {count:4} ({percentage:.2f}%)")

    print("\nCATEGORY DISTRIBUTION")
    print(f"{'Category':15} {'Train':>8} {'Validation':>12} {'Test':>8}")

    for category in ("oil", "no_oil", "lookalike"):
        counts = category_counts[category]
        print(
            f"{category:15} "
            f"{counts['train']:8} "
            f"{counts['validation']:12} "
            f"{counts['test']:8}"
        )

    print("\nOIL COVERAGE DISTRIBUTION")
    print(f"{'Coverage':20} {'Train':>8} {'Validation':>12} {'Test':>8}")

    for coverage in sorted(coverage_counts):
        counts = coverage_counts[coverage]
        print(
            f"{coverage:20} "
            f"{counts['train']:8} "
            f"{counts['validation']:12} "
            f"{counts['test']:8}"
        )

    print("\nINTEGRITY CHECKS")
    print(f"Every eligible scene assigned : YES")
    print(f"Duplicate-group leakage        : {len(leaking_groups)}")
    print(f"Image/mask paths verified      : {2 * len(eligible)}")

    print(f"\nSaved to: {args.output}")
    print("\nVALIDATION: PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
