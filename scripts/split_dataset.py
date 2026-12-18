
from pathlib import Path
from collections import defaultdict
import hashlib
import random
import csv
import shutil
import re

from PIL import Image

from label_mapping import PLANT_NAME_MAPPING, PLANT_PART_MAPPING


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

SOURCE = Path.home() / "Documents" / "plant_dataset"

OUTPUT = (
    Path.home()
    / "Documents"
    / "ayurvedic_25_plant_project"
    / "dataset_split"
)

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}

SMALL_IMAGE = (
    "Apamarga/stem/"
    "5e186a1de0f0773d5796916ca0c9a4f20a43d166.jpeg"
)

# Keep True until all checks pass.
DRY_RUN = False

random.seed(42)


# --------------------------------------------------
# 2. SHA-256 FUNCTION
# --------------------------------------------------

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# --------------------------------------------------
# 3. MAIN FUNCTION
# --------------------------------------------------

def main():

    if not SOURCE.is_dir():
        raise SystemExit(
            f"Source folder not found: {SOURCE}"
        )

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise SystemExit(
            f"Output folder is not empty: {OUTPUT}. "
            "Use a new empty output folder."
        )

    groups = defaultdict(list)

    excluded = 0
    unreadable = 0

    print("Scanning images and grouping exact duplicates...")

    # --------------------------------------------------
    # 4. SCAN ORIGINAL DATASET
    # --------------------------------------------------

    for plant_dir in sorted(SOURCE.iterdir()):

        if not plant_dir.is_dir():
            continue

        if plant_dir.name not in PLANT_NAME_MAPPING:
            raise SystemExit(
                f"Unmapped plant folder: {plant_dir.name}"
            )

        for part_dir in sorted(plant_dir.iterdir()):

            if not part_dir.is_dir():
                continue

            if part_dir.name not in PLANT_PART_MAPPING:
                raise SystemExit(
                    f"Unmapped plant part: {part_dir.name}"
                )

            for image in sorted(part_dir.rglob("*")):

                if not image.is_file():
                    continue

                if image.suffix.lower() not in VALID_EXTENSIONS:
                    continue

                relative = image.relative_to(
                    SOURCE
                ).as_posix()

                # Exclude the known undersized image.
                if relative == SMALL_IMAGE:
                    excluded += 1
                    continue

                try:
                    with Image.open(image) as img:
                        img.verify()

                    image_hash = sha256(image)

                    record = {
                        "source": image,
                        "plant_species": (
                            PLANT_NAME_MAPPING[plant_dir.name]
                        ),
                        "plant_part": (
                            PLANT_PART_MAPPING[part_dir.name]
                        ),
                    }

                    groups[image_hash].append(record)

                except Exception as error:
                    unreadable += 1

                    print(
                        f"Unreadable image: {image}"
                    )
                    print(f"Reason: {error}")

    
    # --------------------------------------------------
    # 5. GROUP EXACT AND NEAR DUPLICATES BY PLANT/PART
    # --------------------------------------------------

    exact_groups = list(groups.values())

    parent = list(range(len(exact_groups)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    path_to_group = {}

    for index, image_group in enumerate(exact_groups):
        for record in image_group:
            path_to_group[str(record["source"])] = index

    report_path = (
        Path.home()
        / "Documents"
        / "ayurvedic_25_plant_project"
        / "results"
        / "near_duplicate_report.txt"
    )

    if not report_path.exists():
        raise SystemExit(
            f"Near-duplicate report not found: {report_path}"
        )

    report_text = report_path.read_text(encoding="utf-8")

    pattern = re.compile(
        r"Hash distance: (\d+)\s+"
        r"Image 1: (.+)\s+"
        r"Image 2: (.+)"
    )

    matched = 0
    skipped_conflicts = 0

    for distance, path1, path2 in pattern.findall(report_text):

        path1 = path1.strip()
        path2 = path2.strip()

        if path1 not in path_to_group or path2 not in path_to_group:
            continue

        group_a = path_to_group[path1]
        group_b = path_to_group[path2]

        records_a = exact_groups[group_a]
        records_b = exact_groups[group_b]

        labels_a = {
            (r["plant_species"], r["plant_part"])
            for r in records_a
        }

        labels_b = {
            (r["plant_species"], r["plant_part"])
            for r in records_b
        }

        if labels_a != labels_b:
            skipped_conflicts += 1
            print(
                "\nSkipped cross-label near-duplicate:"
                f"\n{path1}"
                f"\n{path2}"
            )
            continue

        union(group_a, group_b)
        matched += 1

    merged_groups = defaultdict(list)

    for index, image_group in enumerate(exact_groups):
        merged_groups[find(index)].extend(image_group)

    combination_groups = defaultdict(list)

    for image_group in merged_groups.values():

        labels = {
            (record["plant_species"], record["plant_part"])
            for record in image_group
        }

        if len(labels) != 1:
            raise SystemExit(
                f"Conflicting labels in merged group: {labels}"
            )

        label = next(iter(labels))
        combination_groups[label].append(image_group)

    print("\nDUPLICATE GROUPING SUMMARY")
    print(f"Exact image groups: {len(exact_groups)}")
    print(f"Near-duplicate matches processed: {matched}")
    print(f"Cross-label matches skipped: {skipped_conflicts}")
    print(f"Combined groups: {len(merged_groups)}")


    # --------------------------------------------------
    # 6. CREATE TRAIN / VALIDATION / TEST SPLITS
    # --------------------------------------------------

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    print("\nCreating plant-part-wise splits...")

    for label, image_groups in sorted(
        combination_groups.items()
    ):

        random.shuffle(image_groups)

        n = len(image_groups)

        if n >= 3:

            n_train = max(
                1,
                round(n * 0.70)
            )

            n_validation = max(
                1,
                round(n * 0.15)
            )

            n_test = n - n_train - n_validation

            if n_test < 1:
                n_train -= 1
                n_test = 1

        elif n == 2:

            # Two independent groups cannot cover
            # all three splits.
            n_train = 1
            n_validation = 1
            n_test = 0

        else:

            # One independent group: training only.
            n_train = 1
            n_validation = 0
            n_test = 0

        allocations = {
            "train": image_groups[:n_train],

            "validation": image_groups[
                n_train:n_train + n_validation
            ],

            "test": image_groups[
                n_train + n_validation:
            ],
        }

        for split_name, allocated_groups in allocations.items():

            for image_group in allocated_groups:

                splits[split_name].extend(
                    image_group
                )

    # --------------------------------------------------
    # FINAL DATA-LEAKAGE CHECK
    # --------------------------------------------------

    record_split = {}

    for split_name, records in splits.items():
        for record in records:
            record_split[str(record["source"])] = split_name

    leakage_count = 0

    for image_group in merged_groups.values():
        assigned_splits = {
            record_split[str(record["source"])]
            for record in image_group
        }

        if len(assigned_splits) > 1:
            leakage_count += 1

    print("\nFINAL DATA-LEAKAGE CHECK")

    if leakage_count == 0:
        print("PASS: No grouped duplicate images cross splits.")
    else:
        print(f"FAIL: {leakage_count} groups cross splits.")
        raise SystemExit("Stop: data leakage detected.")


    # --------------------------------------------------
    # 7. SPLIT SUMMARY
    # --------------------------------------------------

    total = sum(
        len(group)
        for group in groups.values()
    )

    duplicate_groups = list(groups.values())

    print("\nSPLIT SUMMARY")

    for split_name, records in splits.items():

        print(
            f"{split_name}: {len(records)} images"
        )

    print(
        f"Unique exact-image groups: "
        f"{len(duplicate_groups)}"
    )

    print(f"Usable images: {total}")

    print(
        f"Excluded undersized images: {excluded}"
    )

    print(
        f"Unreadable images: {unreadable}"
    )

    print(
        f"Duplicate extra copies: "
        f"{total - len(duplicate_groups)}"
    )

    # --------------------------------------------------
    # 8. PLANT SPECIES AND PART COVERAGE
    # --------------------------------------------------

    print("\nCLASS DISTRIBUTION CHECK")

    for split_name, records in splits.items():

        species = {
            record["plant_species"]
            for record in records
        }

        parts = {
            record["plant_part"]
            for record in records
        }

        print(f"\n{split_name.upper()}")

        print(
            "Plant species represented:",
            len(species)
        )

        print(
            "Plant parts represented:",
            sorted(parts)
        )

    all_species = set(
        PLANT_NAME_MAPPING.values()
    )

    print("\nMISSING SPECIES BY SPLIT")

    for split_name, records in splits.items():

        present = {
            record["plant_species"]
            for record in records
        }

        missing = sorted(
            all_species - present
        )

        print(
            f"{split_name}: "
            f"{missing if missing else 'None'}"
        )

    # --------------------------------------------------
    # 9. PLANT-SPECIES + PLANT-PART CHECK
    # --------------------------------------------------

    print(
        "\nPLANT-SPECIES + PLANT-PART CHECK"
    )

    all_combinations = {
        (
            record["plant_species"],
            record["plant_part"]
        )
        for records in splits.values()
        for record in records
    }

    print(
        "Total combinations:",
        len(all_combinations)
    )

    for split_name, records in splits.items():

        present = {
            (
                record["plant_species"],
                record["plant_part"]
            )
            for record in records
        }

        missing = sorted(
            all_combinations - present
        )

        print(f"\n{split_name.upper()}")

        print(
            "Combinations represented:",
            len(present)
        )

        print("Missing combinations:")

        if missing:

            for species, part in missing:

                print(
                    f"  {species} - {part}"
                )

        else:

            print("  None")

    # --------------------------------------------------
    # 10. DRY RUN PROTECTION
    # --------------------------------------------------

    if DRY_RUN:

        print(
            "\nDRY RUN COMPLETE — nothing was copied."
        )

        return

    # --------------------------------------------------
    # 11. COPY DATASET AFTER APPROVAL
    # --------------------------------------------------

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name, records in splits.items():

        image_dir = (
            OUTPUT
            / split_name
            / "images"
        )

        image_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        csv_path = (
            OUTPUT
            / split_name
            / "labels.csv"
        )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "filename",
                    "plant_species",
                    "plant_part",
                ],
            )

            writer.writeheader()

            for index, record in enumerate(
                records,
                start=1
            ):

                source = record["source"]

                filename = (
                    f"{index:05d}_"
                    f"{source.stem}"
                    f"{source.suffix.lower()}"
                )

                shutil.copy2(
                    source,
                    image_dir / filename
                )

                writer.writerow({
                    "filename": filename,

                    "plant_species": (
                        record["plant_species"]
                    ),

                    "plant_part": (
                        record["plant_part"]
                    ),
                })

    print(
        f"\nDataset copied to: {OUTPUT}"
    )


# --------------------------------------------------
# 12. RUN
# --------------------------------------------------

if __name__ == "__main__":
    main()
