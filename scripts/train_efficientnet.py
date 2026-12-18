
import os
import torch
import torch.nn as nn
import torch.optim as optim

from dataset_loader import train_loader, validation_loader
from model_efficientnet import HerbalPlantEfficientNetB0


# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# Initialize model
model = HerbalPlantEfficientNetB0().to(device)


# Loss functions
species_criterion = nn.CrossEntropyLoss()
part_criterion = nn.CrossEntropyLoss()


# Optimizer: train only the classification heads
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)


# Checkpoint settings
os.makedirs("saved_models", exist_ok=True)

best_validation_loss = float("inf")
epochs = 20


# Training loop
for epoch in range(epochs):

    model.train()

    running_loss = 0.0
    correct_species = 0
    correct_parts = 0
    total = 0

    for images, species_labels, part_labels in train_loader:

        images = images.to(device)
        species_labels = species_labels.to(device)
        part_labels = part_labels.to(device)

        optimizer.zero_grad()

        species_outputs, part_outputs = model(images)

        species_loss = species_criterion(
            species_outputs, species_labels
        )

        part_loss = part_criterion(
            part_outputs, part_labels
        )

        loss = species_loss + part_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted_species = torch.max(species_outputs, 1)
        _, predicted_parts = torch.max(part_outputs, 1)

        total += species_labels.size(0)

        correct_species += (
            predicted_species == species_labels
        ).sum().item()

        correct_parts += (
            predicted_parts == part_labels
        ).sum().item()

    training_loss = running_loss / len(train_loader)

    training_species_accuracy = (
        100 * correct_species / total
    )

    training_part_accuracy = (
        100 * correct_parts / total
    )


    # Validation
    model.eval()

    validation_loss = 0.0
    val_correct_species = 0
    val_correct_parts = 0
    val_total = 0

    with torch.no_grad():

        for images, species_labels, part_labels in validation_loader:

            images = images.to(device)
            species_labels = species_labels.to(device)
            part_labels = part_labels.to(device)

            species_outputs, part_outputs = model(images)

            species_loss = species_criterion(
                species_outputs, species_labels
            )

            part_loss = part_criterion(
                part_outputs, part_labels
            )

            loss = species_loss + part_loss

            validation_loss += loss.item()

            _, predicted_species = torch.max(species_outputs, 1)
            _, predicted_parts = torch.max(part_outputs, 1)

            val_total += species_labels.size(0)

            val_correct_species += (
                predicted_species == species_labels
            ).sum().item()

            val_correct_parts += (
                predicted_parts == part_labels
            ).sum().item()

    validation_loss /= len(validation_loader)

    validation_species_accuracy = (
        100 * val_correct_species / val_total
    )

    validation_part_accuracy = (
        100 * val_correct_parts / val_total
    )


    # Display results
    print(f"\nEpoch [{epoch + 1}/{epochs}]")
    print(f"Training Loss: {training_loss:.4f}")

    print(
        f"Training Species Accuracy: "
        f"{training_species_accuracy:.2f}%"
    )

    print(
        f"Training Plant-Part Accuracy: "
        f"{training_part_accuracy:.2f}%"
    )

    print(f"Validation Loss: {validation_loss:.4f}")

    print(
        f"Validation Species Accuracy: "
        f"{validation_species_accuracy:.2f}%"
    )

    print(
        f"Validation Plant-Part Accuracy: "
        f"{validation_part_accuracy:.2f}%"
    )


    # Save checkpoint with lowest validation loss
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss
            },
            "saved_models/best_efficientnet_herbal_plant_cnn.pth"
        )

        print("Best model saved!")


print("\nEfficientNet-B0 training completed!")

print(
    "Best model location: "
    "saved_models/best_efficientnet_herbal_plant_cnn.pth"
)
