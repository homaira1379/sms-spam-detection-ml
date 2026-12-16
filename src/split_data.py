
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

RANDOM_STATE = 42

# Load the cleaned dataset
df = pd.read_csv(DATA_DIR / "cleaned_sms.csv")

# Split into 70% training and 30% temporary data
train, temp = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["target"]
)

# Split temporary data into validation and testing
val, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp["target"]
)

# Check that no identical messages overlap
assert set(train["message"]).isdisjoint(val["message"])
assert set(train["message"]).isdisjoint(test["message"])
assert set(val["message"]).isdisjoint(test["message"])

# Save the three datasets
train.to_csv(DATA_DIR / "train.csv", index=False)
val.to_csv(DATA_DIR / "validation.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)

# Display split statistics
for name, dataset in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:
    print(f"\n=== {name.upper()} DATASET ===")
    print("Total samples:", len(dataset))
    print(dataset["label"].value_counts())
    print("Class percentages:")
    print(dataset["label"].value_counts(normalize=True) * 100)

print("\nRandom state:", RANDOM_STATE)
print("No identical messages overlap between splits.")
print("Dataset splitting completed successfully.")