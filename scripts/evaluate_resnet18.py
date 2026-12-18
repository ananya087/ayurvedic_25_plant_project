
from pathlib import Path

import torch
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset_loader import test_loader, SPECIES_NAMES, PART_NAMES
from model_resnet18 import HerbalPlantResNet18


# 1. Device
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# 2. Load ResNet18 checkpoint
PROJECT_DIR = Path.home() / "Documents" / "ayurvedic_25_plant_project"

MODEL_PATH = (
    PROJECT_DIR
    / "saved_models"
    / "best_resnet18_herbal_plant_cnn.pth"
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = HerbalPlantResNet18().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded ResNet18 checkpoint from epoch:", checkpoint["epoch"])
print("Using device:", DEVICE)


# 3. Predictions
true_species = []
predicted_species = []

true_parts = []
predicted_parts = []

with torch.no_grad():

    for images, species_labels, part_labels in test_loader:

        images = images.to(DEVICE)

        species_output, part_output = model(images)

        species_predictions = torch.argmax(species_output, dim=1)
        part_predictions = torch.argmax(part_output, dim=1)

        true_species.extend(species_labels.tolist())
        predicted_species.extend(species_predictions.cpu().tolist())

        true_parts.extend(part_labels.tolist())
        predicted_parts.extend(part_predictions.cpu().tolist())


# 4. Accuracy
species_accuracy = accuracy_score(
    true_species, predicted_species
)

part_accuracy = accuracy_score(
    true_parts, predicted_parts
)

print("\n========== RESNET18 TEST RESULTS ==========")

print(f"Species Accuracy: {species_accuracy * 100:.2f}%")
print(f"Plant-Part Accuracy: {part_accuracy * 100:.2f}%")


# 5. Species report
print("\n========== SPECIES CLASSIFICATION REPORT ==========")

print(
    classification_report(
        true_species,
        predicted_species,
        labels=list(range(len(SPECIES_NAMES))),
        target_names=SPECIES_NAMES,
        zero_division=0
    )
)


# 6. Plant-part report
print("\n========== PLANT-PART CLASSIFICATION REPORT ==========")

print(
    classification_report(
        true_parts,
        predicted_parts,
        labels=list(range(len(PART_NAMES))),
        target_names=PART_NAMES,
        zero_division=0
    )
)


# 7. Save separate confusion matrices
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

species_matrix = confusion_matrix(
    true_species,
    predicted_species,
    labels=list(range(len(SPECIES_NAMES)))
)

part_matrix = confusion_matrix(
    true_parts,
    predicted_parts,
    labels=list(range(len(PART_NAMES)))
)

pd.DataFrame(
    species_matrix,
    index=SPECIES_NAMES,
    columns=SPECIES_NAMES
).to_csv(
    RESULTS_DIR / "resnet18_species_confusion_matrix.csv"
)

pd.DataFrame(
    part_matrix,
    index=PART_NAMES,
    columns=PART_NAMES
).to_csv(
    RESULTS_DIR / "resnet18_part_confusion_matrix.csv"
)

print("\nResNet18 confusion matrices saved in:", RESULTS_DIR)
print("ResNet18 evaluation completed successfully!")
