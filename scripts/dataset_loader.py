
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Project paths
PROJECT_DIR = Path.home() / "Documents" / "ayurvedic_25_plant_project"
DATASET_DIR = PROJECT_DIR / "dataset_split"


# Image settings
IMAGE_SIZE = 224
BATCH_SIZE = 32


# Read all labels to create consistent mappings
all_labels = pd.concat(
    [
        pd.read_csv(DATASET_DIR / split / "labels.csv")
        for split in ["train", "validation", "test"]
    ],
    ignore_index=True
)

SPECIES_NAMES = sorted(all_labels["plant_species"].unique())
PART_NAMES = sorted(all_labels["plant_part"].unique())

SPECIES_TO_INDEX = {
    name: index for index, name in enumerate(SPECIES_NAMES)
}

PART_TO_INDEX = {
    name: index for index, name in enumerate(PART_NAMES)
}


# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


class HerbalPlantDataset(Dataset):

    def __init__(self, split):
        self.image_dir = DATASET_DIR / split / "images"
        self.labels = pd.read_csv(
            DATASET_DIR / split / "labels.csv"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        row = self.labels.iloc[index]

        image_path = self.image_dir / row["filename"]

        image = Image.open(image_path).convert("RGB")
        image = image_transform(image)

        species_label = SPECIES_TO_INDEX[row["plant_species"]]
        part_label = PART_TO_INDEX[row["plant_part"]]

        return (
            image,
            torch.tensor(species_label, dtype=torch.long),
            torch.tensor(part_label, dtype=torch.long)
        )


# Create datasets
train_dataset = HerbalPlantDataset("train")
validation_dataset = HerbalPlantDataset("validation")
test_dataset = HerbalPlantDataset("test")


# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Verify the loader
if __name__ == "__main__":

    print("Plant species:", len(SPECIES_NAMES))
    print("Plant parts:", len(PART_NAMES))

    print("\nSpecies mapping:")
    print(SPECIES_TO_INDEX)

    print("\nPlant-part mapping:")
    print(PART_TO_INDEX)

    images, species, parts = next(iter(train_loader))

    print("\nBatch verification:")
    print("Image shape:", images.shape)
    print("Species labels shape:", species.shape)
    print("Plant-part labels shape:", parts.shape)

    print("\nDataset loader is working successfully!")
