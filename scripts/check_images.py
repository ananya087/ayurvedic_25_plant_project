from pathlib import Path
from PIL import Image

DATASET = Path.home() / "Documents" / "plant_dataset"

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

total = 0
bad = []
small = []

for path in DATASET.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions:
        total += 1
        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                width, height = img.size
                if width < 100 or height < 100:
                    small.append((path, width, height))

        except Exception as error:
            bad.append((path, str(error)))

print("TOTAL IMAGES:", total)
print("CORRUPTED IMAGES:", len(bad))
print("SMALL IMAGES:", len(small))

for path, error in bad:
    print("CORRUPTED:", path, error)

for path, width, height in small:
    print("SMALL:", path, width, height)

print("Validation complete. No files were modified or deleted.")