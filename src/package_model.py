
import json
import hashlib
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "controlled_dataset.csv"
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.json"

MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = MODEL_DIR / "budget_categoriser_v1.joblib"
REGISTRY_PATH = ARTIFACT_DIR / "model_registry.json"
CONTRACT_PATH = ARTIFACT_DIR / "inference_contract.json"


def calculate_checksum(file_path):
    """Calculate SHA-256 checksum of the saved model."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():

    print("====================================")
    print("MODEL PACKAGING")
    print("STUDENT BUDGET CATEGORISER")
    print("====================================")

    # Load configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df[config["text_column"]].astype(str)
    y = df[config["target_column"]]

    # Build candidate model
    model = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB(
            alpha=config["candidate_model"]["alpha"]
        ))
    ])

    # Train using the full controlled dataset
    model.fit(X, y)

    # Create output folders
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Save model
    joblib.dump(model, MODEL_PATH)

    # Calculate model checksum
    checksum = calculate_checksum(MODEL_PATH)

    # Inference contract
    contract = {
        "model_name": "Student Budget Categoriser",
        "model_version": "1.0.0",
        "input": {
            "field": "description",
            "data_type": "string",
            "required": True,
            "example": "Lunch"
        },
        "output": {
            "field": "category",
            "data_type": "string",
            "allowed_values": sorted(y.unique().tolist())
        },
        "invalid_input": "Reject empty or non-string description"
    }

    with open(CONTRACT_PATH, "w", encoding="utf-8") as file:
        json.dump(contract, file, indent=4)

    # Model registry record
    registry = {
        "model_name": "Student Budget Categoriser",
        "model_version": "1.0.0",
        "model_type": "MultinomialNB",
        "framework": "scikit-learn",
        "model_file": "models/budget_categoriser_v1.joblib",
        "sha256": checksum,
        "dataset": "controlled_dataset.csv",
        "training_records": len(df),
        "selection_status": "SELECTED",
        "approval_status": "NOT_APPROVED",
        "approval_reason": (
            "Candidate model achieved a higher Macro F1 than baseline, "
            "but Groceries recall was 0.0 during cross-validation."
        ),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "inference_contract": "artifacts/inference_contract.json"
    }

    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    print("\nModel saved successfully.")
    print(f"Model file: {MODEL_PATH}")
    print(f"SHA-256: {checksum}")
    print(f"Registry: {REGISTRY_PATH}")
    print(f"Contract: {CONTRACT_PATH}")
    print("\nSelection status: SELECTED")
    print("Approval status: NOT_APPROVED")


if __name__ == "__main__":
    main()

