
import torch
import torch.nn as nn

from dataset_loader import SPECIES_NAMES, PART_NAMES


class HerbalPlantCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Output head for plant species
        self.species_classifier = nn.Linear(
            256, len(SPECIES_NAMES)
        )

        # Output head for plant part
        self.part_classifier = nn.Linear(
            256, len(PART_NAMES)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        features = torch.flatten(features, start_dim=1)

        species_output = self.species_classifier(features)
        part_output = self.part_classifier(features)

        return species_output, part_output


if __name__ == "__main__":
    model = HerbalPlantCNN()

    # Test with one batch of 32 images
    sample_images = torch.randn(32, 3, 224, 224)

    species_output, part_output = model(sample_images)

    print("MODEL VERIFICATION")
    print("Species output shape:", species_output.shape)
    print("Plant-part output shape:", part_output.shape)

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Total parameters:", total_parameters)
    print("Model is working successfully!")
