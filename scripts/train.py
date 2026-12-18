
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from dataset_loader import (
    train_loader,
    validation_loader,
    SPECIES_NAMES,
    PART_NAMES
)
from model import HerbalPlantCNN


# --------------------------------------------------
# 1. DEVICE CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", DEVICE)


# --------------------------------------------------
# 2. TRAINING SETTINGS
# --------------------------------------------------

EPOCHS = 20
LEARNING_RATE = 0.001

PROJECT_DIR = Path.home() / "Documents" / "ayurvedic_25_plant_project"
DATASET_DIR = PROJECT_DIR / "dataset_split"
MODEL_DIR = PROJECT_DIR / "saved_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_weighted_herbal_plant_cnn.pth"


# --------------------------------------------------
# 3. CALCULATE CLASS WEIGHTS
# --------------------------------------------------

train_labels = pd.read_csv(
    DATASET_DIR / "train" / "labels.csv"
)

species_counts = (
    train_labels["plant_species"]
    .value_counts()
    .reindex(SPECIES_NAMES, fill_value=0)
)

part_counts = (
    train_labels["plant_part"]
    .value_counts()
    .reindex(PART_NAMES, fill_value=0)
)

if (species_counts == 0).any() or (part_counts == 0).any():
    raise ValueError("A class has no training images. Check the dataset.")

# Square-root inverse-frequency weighting:
# This gives minority classes more importance without
# using extremely large weights.

species_weights = torch.tensor(
    (species_counts.sum() / species_counts) ** 0.5,
    dtype=torch.float32
)

part_weights = torch.tensor(
    (part_counts.sum() / part_counts) ** 0.5,
    dtype=torch.float32
)

# Normalize weights so their average is 1.
species_weights = species_weights / species_weights.mean()
part_weights = part_weights / part_weights.mean()

print("\nClass weights calculated.")
print("Species weight range:",
      round(species_weights.min().item(), 3),
      "to",
      round(species_weights.max().item(), 3))

print("Plant-part weight range:",
      round(part_weights.min().item(), 3),
      "to",
      round(part_weights.max().item(), 3))


# --------------------------------------------------
# 4. INITIALIZE MODEL, LOSS AND OPTIMIZER
# --------------------------------------------------

model = HerbalPlantCNN().to(DEVICE)

species_criterion = nn.CrossEntropyLoss(
    weight=species_weights.to(DEVICE)
)

part_criterion = nn.CrossEntropyLoss(
    weight=part_weights.to(DEVICE)
)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 5. TRAINING AND VALIDATION
# --------------------------------------------------

best_validation_loss = float("inf")

for epoch in range(EPOCHS):

    # ---------------- TRAINING ----------------

    model.train()

    total_train_loss = 0
    total_species_correct = 0
    total_part_correct = 0
    total_train_samples = 0

    for images, species_labels, part_labels in train_loader:

        images = images.to(DEVICE)
        species_labels = species_labels.to(DEVICE)
        part_labels = part_labels.to(DEVICE)

        optimizer.zero_grad()

        species_output, part_output = model(images)

        species_loss = species_criterion(
            species_output, species_labels
        )

        part_loss = part_criterion(
            part_output, part_labels
        )

        total_loss = species_loss + part_loss

        total_loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        total_train_loss += total_loss.item() * batch_size

        total_species_correct += (
            torch.argmax(species_output, dim=1) == species_labels
        ).sum().item()

        total_part_correct += (
            torch.argmax(part_output, dim=1) == part_labels
        ).sum().item()

        total_train_samples += batch_size

    train_loss = total_train_loss / total_train_samples

    train_species_accuracy = (
        total_species_correct / total_train_samples
    )

    train_part_accuracy = (
        total_part_correct / total_train_samples
    )

    # ---------------- VALIDATION ----------------

    model.eval()

    total_validation_loss = 0
    total_val_species_correct = 0
    total_val_part_correct = 0
    total_validation_samples = 0

    with torch.no_grad():

        for images, species_labels, part_labels in validation_loader:

            images = images.to(DEVICE)
            species_labels = species_labels.to(DEVICE)
            part_labels = part_labels.to(DEVICE)

            species_output, part_output = model(images)

            species_loss = species_criterion(
                species_output, species_labels
            )

            part_loss = part_criterion(
                part_output, part_labels
            )

            total_loss = species_loss + part_loss

            batch_size = images.size(0)

            total_validation_loss += (
                total_loss.item() * batch_size
            )

            total_val_species_correct += (
                torch.argmax(species_output, dim=1) == species_labels
            ).sum().item()

            total_val_part_correct += (
                torch.argmax(part_output, dim=1) == part_labels
            ).sum().item()

            total_validation_samples += batch_size

    validation_loss = (
        total_validation_loss / total_validation_samples
    )

    val_species_accuracy = (
        total_val_species_correct / total_validation_samples
    )

    val_part_accuracy = (
        total_val_part_correct / total_validation_samples
    )

    # ---------------- PRINT RESULTS ----------------

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss: {train_loss:.4f}")
    print(
        f"Training Species Accuracy: "
        f"{train_species_accuracy * 100:.2f}%"
    )
    print(
        f"Training Plant-Part Accuracy: "
        f"{train_part_accuracy * 100:.2f}%"
    )

    print(f"Validation Loss: {validation_loss:.4f}")
    print(
        f"Validation Species Accuracy: "
        f"{val_species_accuracy * 100:.2f}%"
    )
    print(
        f"Validation Plant-Part Accuracy: "
        f"{val_part_accuracy * 100:.2f}%"
    )

    # ---------------- SAVE BEST MODEL ----------------

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "species_names": SPECIES_NAMES,
                "part_names": PART_NAMES,
                "epoch": epoch + 1,
                "validation_loss": validation_loss,
                "species_weights": species_weights,
                "part_weights": part_weights
            },
            BEST_MODEL_PATH
        )

        print("Best weighted model saved!")

print("\nWeighted training completed!")
print("Best model location:", BEST_MODEL_PATH)
