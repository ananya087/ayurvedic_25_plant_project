
from pathlib import Path
from label_mapping import PLANT_NAME_MAPPING, PLANT_PART_MAPPING

SOURCE = Path.home() / "Documents" / "plant_dataset"

plant_folders = sorted(
    p.name for p in SOURCE.iterdir() if p.is_dir()
)

print("CHECKING PLANT FOLDERS\n")

missing_plants = []

for plant in plant_folders:
    if plant not in PLANT_NAME_MAPPING:
        missing_plants.append(plant)
        print("MISSING:", plant)
    else:
        print(f"OK: {plant} -> {PLANT_NAME_MAPPING[plant]}")

print("\nCHECKING PLANT PART FOLDERS\n")

missing_parts = set()

for plant in plant_folders:
    for part in (SOURCE / plant).iterdir():
        if part.is_dir() and part.name not in PLANT_PART_MAPPING:
            missing_parts.add(part.name)

if missing_parts:
    for part in sorted(missing_parts):
        print("MISSING PART:", part)
else:
    print("All plant-part folders are mapped.")

print("\nSUMMARY")
print("Plant folders:", len(plant_folders))
print("Missing plant mappings:", len(missing_plants))
print("Missing plant-part mappings:", len(missing_parts))
