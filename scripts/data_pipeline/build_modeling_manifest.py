import argparse
import csv
import sys
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MASTER = PROJECT_ROOT / "data" / "manifests" / "master_manifest.csv"
DEFAULT_AUDIT = PROJECT_ROOT / "data" / "manifests" / "duplicate_image_audit.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "manifests" / "modeling_manifest.csv"

# Decisions from the completed duplicate investigation.
DUPLICATE_DECISIONS = {
    "DUP_0001": {
        "canonical": "sentinel1_part1_oil_00356",
        "excluded": {
            "sentinel1_part1_oil_00357":
                "Exact duplicate of canonical scene sentinel1_part1_oil_00356"
        },
    },
    "DUP_0002": {
        "canonical": None,
        "excluded": {
            "sentinel1_part1_oil_00007":
                "Duplicate image with conflicting mask annotation; investigation pending",
            "sentinel1_part1_oil_01339":
                "Duplicate image with conflicting mask annotation; investigation pending",
        },
    },
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    if not columns:
        raise ValueError(f"CSV has no header: {path}")

    return rows, columns


def main():
    parser = argparse.ArgumentParser(
        description="Build a modeling-ready manifest without modifying the master manifest."
    )
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.master.exists():
        raise FileNotFoundError(f"Master manifest not found: {args.master}")

    if not args.audit.exists():
        raise FileNotFoundError(f"Duplicate audit not found: {args.audit}")

    if args.output.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {args.output}\n"
            "Use --force only if you intentionally want to replace it."
        )

    master_rows, master_columns = read_csv(args.master)
    audit_rows, audit_columns = read_csv(args.audit)

    if "scene_id" not in master_columns:
        raise ValueError("master_manifest.csv must contain scene_id.")

    if "scene_id" not in audit_columns:
        raise ValueError("duplicate_image_audit.csv must contain scene_id.")

    if "duplicate_group" not in audit_columns:
        raise ValueError(
            "duplicate_image_audit.csv must contain duplicate_group. "
            f"Found columns: {audit_columns}"
        )

    # Verify that the duplicate audit contains the expected groups and members.
    audit_groups = {}

    for row in audit_rows:
        group = (row.get("duplicate_group") or "").strip()
        scene_id = (row.get("scene_id") or "").strip()

        if group and scene_id:
            audit_groups.setdefault(group, set()).add(scene_id)

    for group, decision in DUPLICATE_DECISIONS.items():
        expected = set(decision["excluded"].keys())
        if decision["canonical"]:
            expected.add(decision["canonical"])
        actual = audit_groups.get(group, set())

        if actual != expected:
            raise ValueError(
                f"Duplicate group {group} does not match expected members.\n"
                f"Expected: {sorted(expected)}\n"
                f"Found: {sorted(actual)}\n"
                "Do not proceed until the audit is checked."
            )

    # Ensure scene IDs are unique in the master manifest.
    scene_ids = [row["scene_id"].strip() for row in master_rows]

    if len(scene_ids) != len(set(scene_ids)):
        raise ValueError("Duplicate scene_id values found in master manifest.")

    master_id_set = set(scene_ids)

    # Ensure every duplicate-audit scene exists in the master manifest.
    for group, members in audit_groups.items():
        for scene_id in members:
            if scene_id not in master_id_set:
                raise ValueError(
                    f"{scene_id} from {group} is missing from master manifest."
                )

    output_columns = list(master_columns)

    additional_columns = [
        "duplicate_group",
        "canonical_scene_id",
        "modeling_eligible",
        "exclusion_reason",
    ]

    for column in additional_columns:
        if column not in output_columns:
            output_columns.append(column)

    output_rows = []

    for row in master_rows:
        scene_id = row["scene_id"].strip()

        row["duplicate_group"] = ""
        row["canonical_scene_id"] = scene_id
        row["modeling_eligible"] = "True"
        row["exclusion_reason"] = ""

        for group, decision in DUPLICATE_DECISIONS.items():
            if scene_id in decision["excluded"]:
                row["duplicate_group"] = group
                row["canonical_scene_id"] = (
                    decision["canonical"] or ""
                )
                row["modeling_eligible"] = "False"
                row["exclusion_reason"] = decision["excluded"][scene_id]
                break

            if decision["canonical"] == scene_id:
                row["duplicate_group"] = group
                row["canonical_scene_id"] = scene_id
                break

        output_rows.append(row)

    eligible = [
        row for row in output_rows
        if row["modeling_eligible"] == "True"
    ]

    excluded = [
        row for row in output_rows
        if row["modeling_eligible"] == "False"
    ]

    category_counts = Counter(
        row.get("category", "UNKNOWN") for row in eligible
    )

    excluded_counts = Counter(
        row.get("category", "UNKNOWN") for row in excluded
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=output_columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nMODELING MANIFEST CREATED")
    print("=" * 55)
    print(f"Original scenes       : {len(master_rows)}")
    print(f"Eligible scenes       : {len(eligible)}")
    print(f"Excluded scenes      : {len(excluded)}")

    print("\nELIGIBLE SCENES BY CATEGORY")
    for category, count in sorted(category_counts.items()):
        print(f"{category:15}: {count}")

    print("\nEXCLUDED SCENES BY CATEGORY")
    for category, count in sorted(excluded_counts.items()):
        print(f"{category:15}: {count}")

    print("\nDUPLICATE DECISIONS")
    for group, decision in DUPLICATE_DECISIONS.items():
        print(f"\n{group}")
        print(f"Canonical: {decision['canonical'] or 'None'}")
        for scene_id, reason in decision["excluded"].items():
            print(f"Excluded: {scene_id}")
            print(f"Reason  : {reason}")

    print(f"\nSaved to: {args.output}")

    if len(master_rows) != 2570 or len(eligible) != 2567:
        print(
            "\nWARNING: Counts differ from the expected 2570 original "
            "and 2567 eligible scenes. Investigate before splitting.",
            file=sys.stderr,
        )
        return 1

    print("\nVALIDATION: PASSED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

