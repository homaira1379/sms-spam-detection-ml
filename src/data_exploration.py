
from pathlib import Path

import pandas as pd

# Locate the dataset
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "SMSSpamCollection"

# Load the tab-separated dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("=== DATASET OVERVIEW ===")
print("Dataset shape:", df.shape)

print("\n=== FIRST FIVE ROWS ===")
print(df.head())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())

print("\n=== CLASS DISTRIBUTION ===")
print(df["label"].value_counts())

print("\n=== CLASS PERCENTAGES ===")
print(df["label"].value_counts(normalize=True) * 100)

# Calculate the length of each message
df["message_length"] = df["message"].str.len()

print("\n=== MESSAGE LENGTH STATISTICS ===")
print(df["message_length"].describe())
