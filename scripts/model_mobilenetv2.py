
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class HerbalPlantMobileNetV2(nn.Module):
    def __init__(self, num_species=25, num_parts=7):
        super().__init__()

        # Load pretrained MobileNetV2
        self.backbone = mobilenet_v2(
            weights=MobileNet_V2_Weights.DEFAULT
        )

        # Freeze pretrained feature extractor
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Get feature dimension
        in_features = self.backbone.last_channel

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
