
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
from PIL import Image, ImageOps, ImageDraw
import math

DATASET = Path.home() / "Documents" / "plant_dataset"
OUTPUT = Path.home() / "Documents" / "ayurvedic_25_plant_project" / "results" / "duplicate_review"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

OUTPUT.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)

# Find exact duplicates
for path in DATASET.rglob("*"):
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        try:
            digest = sha256(path.read_bytes()).hexdigest()
            groups[digest].append(path)
        except Exception as error:
            print("Could not read:", path, error)

duplicates = [paths for paths in groups.values() if len(paths) > 1]

# Create contact sheets, five duplicate groups per sheet
groups_per_sheet = 5
thumb_w, thumb_h = 240, 180
row_h = 270
sheet_w = 1100

for start in range(0, len(duplicates), groups_per_sheet):
    batch = duplicates[start:start + groups_per_sheet]
    sheet_h = len(batch) * row_h + 30

    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)

    for row, paths in enumerate(batch):
        y = 20 + row * row_h
        draw.text((10, y), f"Duplicate group {start + row + 1}", fill="black")

        for col, path in enumerate(paths[:2]):
            x = 10 + col * 540

            try:
                with Image.open(path) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                    image.thumbnail((thumb_w, thumb_h))
                    sheet.paste(image, (x, y + 25))

                relative_path = str(path.relative_to(DATASET))
                draw.text(
                    (x, y + 210),
                    relative_path[:85],
                    fill="black"
                )
            except Exception as error:
                draw.text((x, y + 25), f"Could not open: {error}", fill="red")

    sheet_number = start // groups_per_sheet + 1
    output_file = OUTPUT / f"duplicate_sheet_{sheet_number:02d}.jpg"
    sheet.save(output_file, quality=90)

print("Exact duplicate groups:", len(duplicates))
print("Contact sheets created:", math.ceil(len(duplicates) / groups_per_sheet))
print("Saved in:", OUTPUT)
