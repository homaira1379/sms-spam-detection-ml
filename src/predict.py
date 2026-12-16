
from pathlib import Path
import joblib

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "tuned_linear_svm.joblib"


def load_artifacts():
    """Load the trained model and TF-IDF vectorizer."""

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)

    return vectorizer, model


def predict_message(message, vectorizer, model):
    """Classify an SMS message as ham or spam."""

    # Apply the same text cleaning used during training
    message = message.strip()

    if not message:
        raise ValueError("Message cannot be empty.")

    # Transform text using the existing vocabulary
    features = vectorizer.transform([message])

    # Predict the message class
    prediction = model.predict(features)[0]

    return "SPAM" if prediction == 1 else "HAM"


def main():

    print("=" * 50)
    print("SMS SPAM DETECTION SYSTEM")
    print("=" * 50)

    vectorizer, model = load_artifacts()

    print("Model: Tuned Linear SVM")
    print("Model loaded successfully.")
    print("Type 'exit' to close the program.")

    while True:

        message = input("\nEnter an SMS message: ").strip()

        if message.lower() == "exit":
            print("Prediction system closed.")
            break

        if not message:
            print("Please enter a valid message.")
            continue

        result = predict_message(
            message, vectorizer, model
        )

        print("Prediction:", result)

        if result == "SPAM":
            print("Warning: Potential spam message.")
        else:
            print("Message classified as legitimate.")


if __name__ == "__main__":
    main()
