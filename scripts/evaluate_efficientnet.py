
import torch
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset_loader import test_loader, SPECIES_NAMES, PART_NAMES
from model_efficientnet import HerbalPlantEfficientNetB0


# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# Load model and best checkpoint
model = HerbalPlantEfficientNetB0().to(device)

checkpoint = torch.load(
    "saved_models/best_efficientnet_herbal_plant_cnn.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

print("Loaded EfficientNet-B0 checkpoint from epoch:", checkpoint["epoch"])

model.eval()


# Store predictions
all_species_predictions = []
all_species_labels = []

all_part_predictions = []
all_part_labels = []


# Evaluate on test set
with torch.no_grad():

    for images, species_labels, part_labels in test_loader:

        images = images.to(device)

        species_outputs, part_outputs = model(images)

        _, species_predictions = torch.max(species_outputs, 1)
        _, part_predictions = torch.max(part_outputs, 1)

        all_species_predictions.extend(
            species_predictions.cpu().numpy()
        )
        all_species_labels.extend(species_labels.numpy())

        all_part_predictions.extend(
            part_predictions.cpu().numpy()
        )
        all_part_labels.extend(part_labels.numpy())


# Calculate accuracy
species_accuracy = accuracy_score(
    all_species_labels, all_species_predictions
)

part_accuracy = accuracy_score(
    all_part_labels, all_part_predictions
)

print("\n========== EFFICIENTNET-B0 TEST RESULTS ==========")
print(f"Species Accuracy: {species_accuracy * 100:.2f}%")
print(f"Plant-Part Accuracy: {part_accuracy * 100:.2f}%")


# Species report
print("\n========== SPECIES CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_species_labels,
        all_species_predictions,
        labels=list(range(len(SPECIES_NAMES))),
        target_names=SPECIES_NAMES,
        zero_division=0
    )
)


# Plant-part report
print("\n========== PLANT-PART CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_part_labels,
        all_part_predictions,
        labels=list(range(len(PART_NAMES))),
        target_names=PART_NAMES,
        zero_division=0
    )
)


# Confusion matrices
species_cm = confusion_matrix(
    all_species_labels,
    all_species_predictions,
    labels=list(range(len(SPECIES_NAMES)))
)

part_cm = confusion_matrix(
    all_part_labels,
    all_part_predictions,
    labels=list(range(len(PART_NAMES)))
)


# Save results
pd.DataFrame(
    species_cm,
    index=SPECIES_NAMES,
    columns=SPECIES_NAMES
).to_csv("results/efficientnet_species_confusion_matrix.csv")

pd.DataFrame(
    part_cm,
    index=PART_NAMES,
    columns=PART_NAMES
).to_csv("results/efficientnet_part_confusion_matrix.csv")


print("\nEfficientNet-B0 confusion matrices saved in: results")
print("EfficientNet-B0 evaluation completed successfully!")
