import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path


CHUNK_SIZE = 8 * 1024 * 1024

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST = (
    PROJECT_ROOT / "data" / "manifests" / "master_manifest.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "manifests" / "duplicate_image_audit.csv"
)


def calculate_sha256(file_path):
    """Calculate SHA-256 without loading the entire file into memory."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        while True:
            chunk = file.read(CHUNK_SIZE)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Audit exact duplicate SAR image files."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    output_path = args.output.resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with manifest_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        scenes = list(csv.DictReader(file))

    print("=" * 65)
    print("SAR IMAGE DUPLICATE AUDIT")
    print("=" * 65)
    print(f"Manifest: {manifest_path}")
    print(f"Scenes:   {len(scenes)}")
    print("\nCalculating SHA-256 checksums...")
    print("Original files will not be modified.")

    hash_groups = defaultdict(list)
    errors = []
    total_bytes = 0

    for index, scene in enumerate(scenes, start=1):
        image_path = Path(scene["image_path"])

        if not image_path.is_file():
            errors.append({
                "scene_id": scene["scene_id"],
                "image_path": str(image_path),
                "error": "Image file not found",
            })
            continue

        try:
            file_size = image_path.stat().st_size
            checksum = calculate_sha256(image_path)

            total_bytes += file_size

            hash_groups[checksum].append({
                "scene_id": scene["scene_id"],
                "dataset_name": scene["dataset_name"],
                "category": scene["category"],
                "image_path": str(image_path),
                "file_size_bytes": file_size,
            })

        except Exception as exc:
            errors.append({
                "scene_id": scene["scene_id"],
                "image_path": str(image_path),
                "error": f"{type(exc).__name__}: {exc}",
            })

        if index % 25 == 0 or index == len(scenes):
            print(
                f"Processed {index}/{len(scenes)} scenes | "
                f"Errors: {len(errors)}"
            )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "scene_id",
        "dataset_name",
        "category",
        "image_path",
        "file_size_bytes",
        "sha256",
        "duplicate_group",
        "is_duplicate",
    ]

    duplicate_groups = {
        checksum: records
        for checksum, records in hash_groups.items()
        if len(records) > 1
    }

    duplicate_group_ids = {
        checksum: f"DUP_{index:04d}"
        for index, checksum in enumerate(
            sorted(duplicate_groups), start=1
        )
    }

    duplicate_scene_count = sum(
        len(records)
        for records in duplicate_groups.values()
    )

    with output_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for checksum, records in hash_groups.items():
            group_id = duplicate_group_ids.get(checksum, "")

            for record in records:
                writer.writerow({
                    **record,
                    "sha256": checksum,
                    "duplicate_group": group_id,
                    "is_duplicate": bool(group_id),
                })

    print("\n" + "=" * 65)
    print("DUPLICATE AUDIT COMPLETE")
    print("=" * 65)

    print(f"Manifest scenes:       {len(scenes)}")
    print(f"Successfully hashed:   {sum(map(len, hash_groups.values()))}")
    print(f"Unique image hashes:   {len(hash_groups)}")
    print(f"Duplicate groups:      {len(duplicate_groups)}")
    print(f"Scenes in such groups: {duplicate_scene_count}")
    print(f"Hashing errors:        {len(errors)}")
    print(f"Data read:             {total_bytes / (1024**3):.2f} GiB")

    if duplicate_groups:
        print("\nDUPLICATE GROUPS:")

        for checksum, records in sorted(duplicate_groups.items()):
            print(
                f"\n{duplicate_group_ids[checksum]} "
                f"({len(records)} identical files)"
            )

            for record in records:
                print(
                    f"  {record['category']:10} "
                    f"{record['scene_id']}"
                )
    else:
        print("\nNo byte-for-byte duplicate images found.")

    if errors:
        error_path = output_path.with_name(
            "duplicate_image_audit_errors.csv"
        )

        with error_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["scene_id", "image_path", "error"],
            )
            writer.writeheader()
            writer.writerows(errors)

        print(f"\nError report: {error_path}")

    print(f"\nAudit CSV: {output_path}")

    if errors:
        print(
            "\nWARNING: Audit is incomplete because some "
            "images could not be hashed."
        )


if __name__ == "__main__":
    main()
