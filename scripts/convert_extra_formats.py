
from pathlib import Path
import subprocess

SOURCE = Path.home() / "Documents" / "plant_dataset"
OUTPUT = (
    Path.home()
    / "Documents"
    / "ayurvedic_25_plant_project"
    / "converted_images"
)

FORMATS = {".heic", ".heif", ".avif"}

OUTPUT.mkdir(parents=True, exist_ok=True)

converted = 0
failed = []

for file in SOURCE.rglob("*"):
    if not file.is_file() or file.suffix.lower() not in FORMATS:
        continue

    relative = file.relative_to(SOURCE)
    destination = (OUTPUT / relative).with_suffix(".jpg")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        failed.append((str(file), "Output already exists"))
        continue

    result = subprocess.run(
        ["sips", "-s", "format", "jpeg", str(file),
         "--out", str(destination)],
        capture_output=True,
        text=True
    )

    if result.returncode == 0 and destination.exists():
        converted += 1
        print("Converted:", relative)
    else:
        failed.append((str(file), result.stderr))

print("\nConversion complete")
print("Successfully converted:", converted)
print("Failed:", len(failed))

for filename, error in failed:
    print("\nFAILED:", filename, error)
