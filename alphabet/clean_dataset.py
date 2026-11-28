import pandas as pd
from pathlib import Path

# Dataset paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

INPUT_FILE = DATASET_DIR / "alphabet_data.csv"
OUTPUT_FILE = DATASET_DIR / "alphabet_data_cleaned.csv"

# Check input file
if not INPUT_FILE.exists():
    raise FileNotFoundError("Original dataset not found!")

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset:", len(df))

# Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# Remove rows with missing values
df = df.dropna()

# Remove exact duplicate rows
df = df.drop_duplicates()

# Check feature columns
feature_columns = [f"feature_{i}" for i in range(63)]

missing_features = [
    col for col in feature_columns if col not in df.columns
]

if missing_features:
    raise ValueError(f"Missing feature columns: {missing_features}")

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nCleaned dataset:", len(df))
print("Alphabet distribution:")
print(df["label"].value_counts().sort_index())

print("\nCleaned dataset saved successfully!")
print("Location:", OUTPUT_FILE)