
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path.home() / "Documents/plant_dataset"
OUTPUT = (
    Path.home()
    / "Documents/ayurvedic_25_plant_project/results/near_duplicate_report.txt"
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THRESHOLD = 10

images = []

print("Scanning images and calculating perceptual hashes...")

for path in ROOT.rglob("*"):
    if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
        try:
            with Image.open(path) as img:
                phash = imagehash.phash(img.convert("RGB"))
            images.append((path, phash))
        except Exception as e:
            print(f"Could not read: {path} ({e})")

print(f"Successfully scanned {len(images)} images.")
print("Comparing images. This may take a few minutes...")

matches = []

for i in range(len(images)):
    for j in range(i + 1, len(images)):
        distance = images[i][1] - images[j][1]

        if distance <= THRESHOLD:
            matches.append((distance, images[i][0], images[j][0]))

matches.sort(key=lambda x: x[0])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as report:
    report.write("NEAR-DUPLICATE IMAGE REPORT\n")
    report.write("===========================\n\n")
    report.write(f"Images scanned: {len(images)}\n")
    report.write(f"Similarity threshold: {THRESHOLD}\n")
    report.write(f"Matching pairs: {len(matches)}\n\n")

    for distance, first, second in matches:
        report.write(f"Hash distance: {distance}\n")
        report.write(f"Image 1: {first}\n")
        report.write(f"Image 2: {second}\n")
        report.write("-" * 60 + "\n")

print(f"\nMatching pairs found: {len(matches)}")
print(f"Report saved to: {OUTPUT}")
print("No images were deleted or modified.")
