
from pathlib import Path
from PIL import Image, ImageDraw
import re

PROJECT = Path.home() / "Documents/ayurvedic_25_plant_project"
REPORT = PROJECT / "results" / "near_duplicate_report.txt"
OUTPUT = PROJECT / "results" / "duplicate_contact_sheet.jpg"

text = REPORT.read_text(encoding="utf-8")

pattern = re.compile(
    r"Hash distance: (\d+)\s+"
    r"Image 1: (.+)\s+"
    r"Image 2: (.+)"
)

pairs = pattern.findall(text)

if not pairs:
    print("No image pairs found in the report.")
    raise SystemExit

cell_w, cell_h = 320, 270
header_h = 35
columns = 2
rows = len(pairs)

sheet = Image.new(
    "RGB",
    (columns * cell_w, rows * (cell_h + header_h)),
    "white"
)
draw = ImageDraw.Draw(sheet)

for i, (distance, path1, path2) in enumerate(pairs):
    y = i * (cell_h + header_h)

    draw.text(
        (10, y + 8),
        f"PAIR {i + 1} | Hash distance: {distance}",
        fill="black"
    )

    for j, path in enumerate((path1.strip(), path2.strip())):
        image_path = Path(path)
        x = j * cell_w

        try:
            with Image.open(image_path) as original:
                img = original.convert("RGB")
                img.thumbnail((cell_w - 20, 200))
                sheet.paste(img, (x + 10, y + header_h + 5))

            draw.text(
                (x + 10, y + header_h + 210),
                image_path.parent.parent.name + "/" +
                image_path.parent.name,
                fill="black"
            )
            draw.text(
                (x + 10, y + header_h + 230),
                image_path.name[:42],
                fill="black"
            )

        except Exception as error:
            draw.text(
                (x + 10, y + header_h + 10),
                f"Could not open: {error}",
                fill="red"
            )

sheet.save(OUTPUT, quality=90)
print(f"Contact sheet created: {OUTPUT}")
print(f"Pairs included: {len(pairs)}")
