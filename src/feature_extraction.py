from pathlib import Path

import pandas as pd
import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

# Create the models directory if it does not exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load training and validation datasets
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

# Configure TF-IDF
vectorizer = TfidfVectorizer(
    lowercase=True,
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

# Learn vocabulary from training data only
X_train = vectorizer.fit_transform(train["message"])

# Transform validation data without learning again
X_val = vectorizer.transform(val["message"])

# Save the extracted features
save_npz(DATA_DIR / "X_train.npz", X_train)
save_npz(DATA_DIR / "X_validation.npz", X_val)

# Save the fitted vectorizer
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

print("=== TF-IDF FEATURE EXTRACTION ===")
print("Training matrix shape:", X_train.shape)
print("Validation matrix shape:", X_val.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

print("\nSample vocabulary:")
print(vectorizer.get_feature_names_out()[:20])

print("\nFeature extraction completed successfully.")