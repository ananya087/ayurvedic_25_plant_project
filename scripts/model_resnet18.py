
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from dataset_loader import SPECIES_NAMES, PART_NAMES


class HerbalPlantResNet18(nn.Module):

    def __init__(self):
        super().__init__()

        # Load pretrained ResNet18
        self.backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Freeze pretrained layers initially
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        input_features = self.backbone.fc.in_features

        # Remove original ImageNet classifier
        self.backbone.fc = nn.Identity()

        # Output head for 25 plant species
        self.species_classifier = nn.Linear(
            input_features,
            len(SPECIES_NAMES)
        )

        # Output head for 7 plant parts
        self.part_classifier = nn.Linear(
            input_features,
            len(PART_NAMES)
        )

    def forward(self, x):
        features = self.backbone(x)

        species_output = self.species_classifier(features)
        part_output = self.part_classifier(features)

        return species_output, part_output


if __name__ == "__main__":

    model = HerbalPlantResNet18()

    sample_input = torch.randn(4, 3, 224, 224)

    species_output, part_output = model(sample_input)

    print("Species output shape:", species_output.shape)
    print("Plant-part output shape:", part_output.shape)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    print("ResNet18 model created successfully!")
