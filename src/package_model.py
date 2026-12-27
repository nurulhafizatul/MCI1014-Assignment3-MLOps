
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

CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.json"
EVALUATION_PATH = PROJECT_ROOT / "artifacts" / "evaluation_results.json"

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

    # Load evaluation results
    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        evaluation = json.load(file)

    # Read actual model selection decision
    quality_gate = evaluation["quality_gate"]

    if quality_gate["passed"]:
        selection_status = "SELECTED"
        approval_status = "PENDING_REVIEW"
        approval_reason = (
            "Candidate passed all defined quality gate criteria. "
            "Further review is required before approval."
        )
    else:
        selection_status = "REJECTED"
        approval_status = "NOT_APPROVED"

        failed_checks = []

        if not quality_gate["macro_f1_passed"]:
            failed_checks.append("minimum Macro F1")

        if not quality_gate["critical_recall_passed"]:
            failed_checks.append("minimum critical-class recall")

        if not quality_gate["better_than_baseline"]:
            failed_checks.append("better-than-baseline requirement")

        approval_reason = (
            "Candidate failed the following quality checks: "
            + ", ".join(failed_checks)
            + "."
        )

    # Load controlled dataset
    data_path = PROJECT_ROOT / config["dataset"]["file"]
    df = pd.read_csv(data_path)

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

    # Save model artifact
    joblib.dump(model, MODEL_PATH)

    # Calculate checksum
    checksum = calculate_checksum(MODEL_PATH)

    # Create inference contract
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
        "invalid_input": (
            "Reject empty or non-string description"
        )
    }

    with open(CONTRACT_PATH, "w", encoding="utf-8") as file:
        json.dump(contract, file, indent=4)

    # Create model registry record
    registry = {
        "model_name": "Student Budget Categoriser",
        "model_version": "1.0.0",
        "model_type": "MultinomialNB",
        "framework": "scikit-learn",
        "model_file": "models/budget_categoriser_v1.joblib",
        "sha256": checksum,
        "dataset": config["dataset"]["file"],
        "dataset_release": config["dataset"]["release"],
        "training_records": len(df),
        "evaluation_run_id": evaluation["run_id"],
        "selection_status": selection_status,
        "approval_status": approval_status,
        "approval_reason": approval_reason,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "inference_contract": "artifacts/inference_contract.json",
        "evaluation_results": "artifacts/evaluation_results.json"
    }

    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    print("\nModel saved successfully.")
    print(f"Model file: {MODEL_PATH}")
    print(f"SHA-256: {checksum}")
    print(f"Registry: {REGISTRY_PATH}")
    print(f"Contract: {CONTRACT_PATH}")

    print("\nSelection status:", selection_status)
    print("Approval status:", approval_status)
    print("Approval reason:", approval_reason)


if __name__ == "__main__":
    main()
