
import joblib
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "budget_categoriser_v1.joblib"


def load_model():
    """Load the saved budget categorisation model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Saved model file not found.")

    model = joblib.load(MODEL_PATH)

    return model


def predict_category(description):
    """Predict a budget category from a transaction description."""

    if not isinstance(description, str):
        raise TypeError("Description must be a string.")

    if not description.strip():
        raise ValueError("Description cannot be empty.")

    model = load_model()

    prediction = model.predict([description])[0]

    return prediction


if __name__ == "__main__":

    result = predict_category("Lunch")

    print("Student Budget Categoriser")
    print("--------------------------")
    print("Description: Lunch")
    print("Predicted category:", result)
