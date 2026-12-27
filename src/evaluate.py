
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "controlled_dataset.csv"
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.json"
OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "evaluation_results.json"


def load_data():
    """Load and validate the controlled dataset."""

    df = pd.read_csv(DATA_PATH)

    required_columns = ["description", "category"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in description or category.")

    return df


def main():

    print("====================================")
    print("MODEL EVALUATION")
    print("STUDENT BUDGET CATEGORISER")
    print("====================================")

    # Load configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    random_state = config["random_state"]
    n_splits = config["cross_validation"]["n_splits"]

    # Load dataset
    df = load_data()

    X_text = df["description"].astype(str)
    y = df["category"]

    class_counts = y.value_counts()

    if class_counts.min() < n_splits:
        raise ValueError(
            "Each category must have at least "
            f"{n_splits} records for {n_splits}-fold validation."
        )

    print(f"\nTotal records: {len(df)}")
    print(f"Number of categories: {y.nunique()}")
    print(f"Cross-validation folds: {n_splits}")
    print(f"Random state: {random_state}")

    print("\nCategory distribution:")
    print(class_counts)

    # Create the same cross-validation strategy for both models
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    # Baseline model
    baseline_model = DummyClassifier(
        strategy=config["baseline_model"]["strategy"]
    )

    # Candidate model
    candidate_model = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB(
            alpha=config["candidate_model"]["alpha"]
        ))
    ])

    # Baseline does not use transaction descriptions
    X_baseline = np.zeros((len(df), 1))

    # Evaluate baseline
    baseline_scores = cross_val_score(
        baseline_model,
        X_baseline,
        y,
        cv=cv,
        scoring="f1_macro"
    )

    baseline_predictions = cross_val_predict(
        baseline_model,
        X_baseline,
        y,
        cv=cv
    )

    # Evaluate candidate
    candidate_scores = cross_val_score(
        candidate_model,
        X_text,
        y,
        cv=cv,
        scoring="f1_macro"
    )

    candidate_predictions = cross_val_predict(
        candidate_model,
        X_text,
        y,
        cv=cv
    )

    # Calculate per-category recall
    categories = sorted(y.unique())

    baseline_recall = recall_score(
        y,
        baseline_predictions,
        labels=categories,
        average=None,
        zero_division=0
    )

    candidate_recall = recall_score(
        y,
        candidate_predictions,
        labels=categories,
        average=None,
        zero_division=0
    )

    # Display results
    print("\n====================================")
    print("EVALUATION RESULTS")
    print("====================================")

    print(
        f"\nBaseline Macro F1: "
        f"{baseline_scores.mean():.4f}"
    )
    print(
        f"Baseline Standard Deviation: "
        f"{baseline_scores.std():.4f}"
    )

    print(
        f"\nCandidate Macro F1: "
        f"{candidate_scores.mean():.4f}"
    )
    print(
        f"Candidate Standard Deviation: "
        f"{candidate_scores.std():.4f}"
    )

    print("\nRecall by Category:")
    for index, category in enumerate(categories):
        print(
            f"{category}: "
            f"Baseline = {baseline_recall[index]:.4f}, "
            f"Candidate = {candidate_recall[index]:.4f}"
        )

    # Candidate selection decision
    candidate_selected = (
        candidate_scores.mean() > baseline_scores.mean()
    )

    if candidate_selected:
        decision = "Candidate model selected"
    else:
        decision = "Candidate model rejected"

    print("\nModel Selection:")
    print(decision)

    # Save evaluation results
    results = {
        "dataset_records": len(df),
        "number_of_categories": int(y.nunique()),
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": n_splits,
            "random_state": random_state
        },
        "baseline": {
            "model": "DummyClassifier",
            "mean_macro_f1": float(baseline_scores.mean()),
            "std_macro_f1": float(baseline_scores.std()),
            "recall_per_category": {
                category: float(baseline_recall[index])
                for index, category in enumerate(categories)
            }
        },
        "candidate": {
            "model": "MultinomialNB",
            "mean_macro_f1": float(candidate_scores.mean()),
            "std_macro_f1": float(candidate_scores.std()),
            "recall_per_category": {
                category: float(candidate_recall[index])
                for index, category in enumerate(categories)
            }
        },
        "selection_decision": decision
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

