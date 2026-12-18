
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project folders
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Test results from the five completed model evaluations
data = {
    "Model": [
        "Custom CNN",
        "Weighted CNN",
        "ResNet18",
        "MobileNetV2",
        "EfficientNet-B0"
    ],
    "Species Accuracy": [
        33.19, 27.39, 72.75, 78.12, 75.51
    ],
    "Plant-Part Accuracy": [
        74.64, 73.33, 83.62, 85.51, 83.48
    ],
    "Species Macro F1": [
        0.27, 0.22, 0.70, 0.77, 0.75
    ],
    "Plant-Part Macro F1": [
        0.29, 0.36, 0.61, 0.63, 0.59
    ]
}

df = pd.DataFrame(data)

# Convert F1 scores to percentages for charting
df["Species Macro F1 (%)"] = df["Species Macro F1"] * 100
df["Plant-Part Macro F1 (%)"] = df["Plant-Part Macro F1"] * 100

# Save comparison table
df.to_csv(
    os.path.join(RESULTS_DIR, "model_comparison.csv"),
    index=False
)

# Chart 1: Accuracy comparison
plt.figure(figsize=(12, 6))

x = range(len(df))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    df["Species Accuracy"],
    width,
    label="Species Accuracy"
)

plt.bar(
    [i + width / 2 for i in x],
    df["Plant-Part Accuracy"],
    width,
    label="Plant-Part Accuracy"
)

plt.xticks(x, df["Model"], rotation=15)
plt.ylabel("Accuracy (%)")
plt.title("Comparison of Models - Test Accuracy")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "model_accuracy_comparison.png"),
    dpi=300
)
plt.show()

# Chart 2: Macro F1 comparison
plt.figure(figsize=(12, 6))

plt.bar(
    [i - width / 2 for i in x],
    df["Species Macro F1 (%)"],
    width,
    label="Species Macro F1"
)

plt.bar(
    [i + width / 2 for i in x],
    df["Plant-Part Macro F1 (%)"],
    width,
    label="Plant-Part Macro F1"
)

plt.xticks(x, df["Model"], rotation=15)
plt.ylabel("Macro F1 Score (%)")
plt.title("Comparison of Models - Macro F1 Score")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "model_f1_comparison.png"),
    dpi=300
)
plt.show()

print("\n========== MODEL COMPARISON ==========")
print(df[[
    "Model",
    "Species Accuracy",
    "Plant-Part Accuracy",
    "Species Macro F1",
    "Plant-Part Macro F1"
]].to_string(index=False))

print("\nComparison files saved in:", RESULTS_DIR)
