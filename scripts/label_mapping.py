
PLANT_NAME_MAPPING = {
    "ALOEVERA": "Aloe Vera",
    "Amruthaballi": "Amruthaballi",
    "Apamarga": "Apamarga",
    "Arjuna": "Arjuna",
    "Ashwagandha": "Ashwagandha",
    "Bael": "Bael",
    "Bhrami": "Brahmi",
    "Bhumyamalaki": "Bhumyamalaki",
    "Gokshura": "Gokshura",
    "Indian Borage": "Indian Borage",
    "Lemongrass": "Lemongrass",
    "Moringa": "Moringa",
    "Nirgundi": "Nirgundi",
    "Parijatha": "Parijatha",
    "Punarnava": "Punarnava",
    "Shankhpushpi": "Shankhpushpi",
    "Shatavari": "Shatavari",
    "Tulsi": "Tulsi",
    "Vasaka": "Vasaka",
    "arka": "Arka",
    "blackpepper": "Black Pepper",
    "curry": "Curry Leaf",
    "fenugreek": "Fenugreek",
    "ginger": "Ginger",
    "hibiscus": "Hibiscus",
}

PLANT_PART_MAPPING = {
    "leaf": "Leaf",
    "flower": "Flower",
    "fruit": "Fruit",
    "bark": "Bark",
    "roots": "Root",
    "root": "Root",
    "stem": "Stem",
    "seed": "Seed",
}

if __name__ == "__main__":
    print("PLANT SPECIES LABELS")
    for folder, label in PLANT_NAME_MAPPING.items():
        print(f"{folder} -> {label}")

    print("\nPLANT PART LABELS")
    for folder, label in PLANT_PART_MAPPING.items():
        print(f"{folder} -> {label}")

    print("\nTotal plant species:", len(PLANT_NAME_MAPPING))
