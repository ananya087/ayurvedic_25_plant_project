
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset_loader import train_loader, validation_loader
from model_resnet18 import HerbalPlantResNet18


# 1. Project paths
PROJECT_DIR = Path.home() / "Documents" / "ayurvedic_25_plant_project"

MODEL_DIR = PROJECT_DIR / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_resnet18_herbal_plant_cnn.pth"


# 2. Training settings
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", DEVICE)


# 3. Initialize model
model = HerbalPlantResNet18().to(DEVICE)


# 4. Define loss functions
species_criterion = nn.CrossEntropyLoss()
part_criterion = nn.CrossEntropyLoss()


# 5. Optimizer
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# 6. Track best validation loss
best_validation_loss = float("inf")


# 7. Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct_species = 0
    correct_parts = 0
    total = 0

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

        loss = species_loss + part_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        species_predictions = torch.argmax(species_output, dim=1)
        part_predictions = torch.argmax(part_output, dim=1)

        correct_species += (
            species_predictions == species_labels
        ).sum().item()

        correct_parts += (
            part_predictions == part_labels
        ).sum().item()

        total += images.size(0)

    train_loss = running_loss / len(train_loader)

    train_species_accuracy = 100 * correct_species / total
    train_part_accuracy = 100 * correct_parts / total


    # 8. Validation
    model.eval()

    validation_loss = 0.0
    validation_correct_species = 0
    validation_correct_parts = 0
    validation_total = 0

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

            loss = species_loss + part_loss

            validation_loss += loss.item()

            species_predictions = torch.argmax(
                species_output, dim=1
            )

            part_predictions = torch.argmax(
                part_output, dim=1
            )

            validation_correct_species += (
                species_predictions == species_labels
            ).sum().item()

            validation_correct_parts += (
                part_predictions == part_labels
            ).sum().item()

            validation_total += images.size(0)

    validation_loss /= len(validation_loader)

    validation_species_accuracy = (
        100 * validation_correct_species / validation_total
    )

    validation_part_accuracy = (
        100 * validation_correct_parts / validation_total
    )


    # 9. Print epoch results
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Species Accuracy: {train_species_accuracy:.2f}%")
    print(f"Training Plant-Part Accuracy: {train_part_accuracy:.2f}%")

    print(f"Validation Loss: {validation_loss:.4f}")
    print(
        f"Validation Species Accuracy: "
        f"{validation_species_accuracy:.2f}%"
    )
    print(
        f"Validation Plant-Part Accuracy: "
        f"{validation_part_accuracy:.2f}%"
    )


    # 10. Save best model
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
            },
            MODEL_PATH
        )

        print("Best ResNet18 model saved!")


print("\nResNet18 training completed!")
print("Best model location:", MODEL_PATH)
