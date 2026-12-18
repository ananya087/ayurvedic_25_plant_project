
from pathlib import Path

root = Path.home() / "Documents/plant_dataset"
valid = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

total = 0

for plant in sorted(root.iterdir()):
    if not plant.is_dir():
        continue

    print(f"\n{plant.name}")
    plant_total = 0

    for part in sorted(plant.iterdir()):
        if not part.is_dir():
            continue

        count = sum(
            1 for f in part.rglob("*")
            if f.is_file() and f.suffix.lower() in valid
        )

        print(f"  {part.name}: {count}")
        plant_total += count

    print(f"  Plant total: {plant_total}")
    total += plant_total

print(f"\nTOTAL IMAGES: {total}")
