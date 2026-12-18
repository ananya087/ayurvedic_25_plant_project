
from pathlib import Path
from collections import defaultdict
from hashlib import sha256

DATASET = Path.home() / "Documents" / "plant_dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

hash_groups = defaultdict(list)

for image_path in DATASET.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
        try:
            file_hash = sha256(image_path.read_bytes()).hexdigest()
            hash_groups[file_hash].append(image_path)
        except Exception as error:
            print(f"Could not read: {image_path} - {error}")

duplicate_groups = [
    paths for paths in hash_groups.values() if len(paths) > 1
]

print("\nEXACT DUPLICATE IMAGE REPORT")
print("=" * 40)

if not duplicate_groups:
    print("No exact duplicates found.")
else:
    for number, paths in enumerate(duplicate_groups, 1):
        print(f"\nDuplicate group {number}:")
        for path in paths:
            print(path)

print("\nTotal duplicate groups:", len(duplicate_groups))
print(
    "Total extra duplicate files:",
    sum(len(group) - 1 for group in duplicate_groups)
)
