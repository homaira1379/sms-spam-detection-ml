
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "SMSSpamCollection"
OUTPUT_PATH = ROOT / "data" / "cleaned_sms.csv"

# Load the original dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("Original dataset size:", len(df))

# Check and remove missing values
print("\nMissing values:")
print(df.isnull().sum())
df = df.dropna().copy()

# Remove unnecessary whitespace
df["message"] = df["message"].str.strip()
df = df[df["message"] != ""]

# Remove exact duplicate rows
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

print("\nDuplicate rows removed:", duplicates)

# Check identical messages with conflicting labels
conflicts = df.groupby("message")["label"].transform("nunique") > 1
print("Conflicting rows removed:", conflicts.sum())
df = df.loc[~conflicts].copy()

# Convert labels into numerical values
df["target"] = df["label"].map({"ham": 0, "spam": 1})

# Verify that all labels are valid
assert df["target"].notna().all()

# Reset row indexes
df = df.reset_index(drop=True)

# Save the cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset size:", len(df))
print("\nFinal class distribution:")
print(df["label"].value_counts())

print("\nCleaned dataset saved successfully.")
