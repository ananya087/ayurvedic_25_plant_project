
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class HerbalPlantEfficientNetB0(nn.Module):

    def __init__(self, num_species=25, num_parts=7):
        super().__init__()

        # Load pretrained EfficientNet-B0
        self.backbone = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT
        )

        # Freeze pretrained feature extractor
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Get feature dimension
        in_features = self.backbone.classifier[1].in_features

        # Replace original classifier
        self.backbone.classifier = nn.Identity()

        # Two classification heads
        self.species_classifier = nn.Linear(
            in_features, num_species
        )

        self.part_classifier = nn.Linear(
            in_features, num_parts
        )

    def forward(self, x):

        features = self.backbone(x)

        species_output = self.species_classifier(features)
        part_output = self.part_classifier(features)

        return species_output, part_output
