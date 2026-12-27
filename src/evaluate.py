
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import recall_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.json"
OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "evaluation_results.json"


def check_quality_gate(
    candidate_macro_f1,
    critical_recall,
    baseline_macro_f1,
    minimum_macro_f1,
    minimum_critical_recall
):
    """Check whether the candidate model meets all quality requirements."""

    macro_f1_passed = (
        candidate_macro_f1 >= minimum_macro_f1
    )

    critical_recall_passed = (
        critical_recall >= minimum_critical_recall
    )

    better_than_baseline = (
        candidate_macro_f1 > baseline_macro_f1
    )

    passed = (
        macro_f1_passed
        and critical_recall_passed
        and better_than_baseline
    )

    return {
        "macro_f1_passed": bool(macro_f1_passed),
        "critical_recall_passed": bool(critical_recall_passed),
        "better_than_baseline": bool(better_than_baseline),
        "passed": bool(passed)
    }


def load_data(config):
    """Load and validate the controlled dataset."""

    data_path = PROJECT_ROOT / config["dataset"]["file"]
    df = pd.read_csv(data_path)

    text_column = config["text_column"]
    target_column = config["target_column"]

    required_columns = [text_column, target_column]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in required columns.")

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
    shuffle = config["cross_validation"]["shuffle"]

    text_column = config["text_column"]
    target_column = config["target_column"]

    critical_class = config["critical_class"]

    minimum_macro_f1 = config["minimum_quality"]["macro_f1"]
    minimum_critical_recall = (
        config["minimum_quality"]["critical_class_recall"]
    )

    # Load dataset
    df = load_data(config)

    X_text = df[text_column].astype(str)
    y = df[target_column]

    class_counts = y.value_counts()

    if class_counts.min() < n_splits:
        raise ValueError(
            "Each category must have at least "
            f"{n_splits} records for {n_splits}-fold validation."
        )

    if critical_class not in y.unique():
        raise ValueError(
            f"Critical class '{critical_class}' not found in dataset."
        )

    print(f"\nTotal records: {len(df)}")
    print(f"Number of categories: {y.nunique()}")
    print(f"Cross-validation folds: {n_splits}")
    print(f"Random state: {random_state}")
    print(f"Critical class: {critical_class}")

    print("\nCategory distribution:")
    print(class_counts)

    # Create cross-validation strategy
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None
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
        scoring=config["primary_metric"]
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
        scoring=config["primary_metric"]
    )

    candidate_predictions = cross_val_predict(
        candidate_model,
        X_text,
        y,
        cv=cv
    )

    # Calculate recall for each category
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

    candidate_recall_by_category = {
        category: float(candidate_recall[index])
        for index, category in enumerate(categories)
    }

    critical_recall = candidate_recall_by_category[critical_class]

    # Identify candidate model errors
    error_records = []

    for index, (actual, predicted) in enumerate(
        zip(y.tolist(), candidate_predictions)
    ):
        if actual != predicted:
            error_records.append({
                "record_number": index + 1,
                "description": str(X_text.iloc[index]),
                "actual_category": str(actual),
                "predicted_category": str(predicted)
            })

    error_examples = error_records[:3]

    # Display evaluation results
    print("\n====================================")
    print("EVALUATION RESULTS")
    print("====================================")

    print(
        f"\nBaseline Macro F1: "
        f"{baseline_scores.mean():.4f}"
    )

    print(
        f"Candidate Macro F1: "
        f"{candidate_scores.mean():.4f}"
    )

    print("\nRecall by Category:")

    for index, category in enumerate(categories):
        print(
            f"{category}: "
            f"Baseline = {baseline_recall[index]:.4f}, "
            f"Candidate = {candidate_recall[index]:.4f}"
        )

    print(f"\nCritical class: {critical_class}")
    print(f"Critical class recall: {critical_recall:.4f}")

    print("\nCandidate model errors:")

    for error in error_examples:
        print(
            f"Description: {error['description']} | "
            f"Actual: {error['actual_category']} | "
            f"Predicted: {error['predicted_category']}"
        )

    # Apply quality gate
    quality_gate = check_quality_gate(
        candidate_macro_f1=candidate_scores.mean(),
        critical_recall=critical_recall,
        baseline_macro_f1=baseline_scores.mean(),
        minimum_macro_f1=minimum_macro_f1,
        minimum_critical_recall=minimum_critical_recall
    )

    candidate_selected = quality_gate["passed"]

    if candidate_selected:
        decision = "Candidate model selected"
    else:
        decision = "Candidate model rejected"

    print("\n====================================")
    print("MODEL SELECTION")
    print("====================================")

    print(
        f"Macro F1 threshold passed: "
        f"{quality_gate['macro_f1_passed']}"
    )

    print(
        f"Critical recall passed: "
        f"{quality_gate['critical_recall_passed']}"
    )

    print(
        f"Better than baseline: "
        f"{quality_gate['better_than_baseline']}"
    )

    print(f"Decision: {decision}")

    # Experiment information
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )

    # Save evaluation results
    results = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": os.environ.get("GITHUB_SHA", "not_recorded"),
        "artifact_location": "artifacts/evaluation_results.json",
        "dataset": {
            "file": config["dataset"]["file"],
            "release": config["dataset"]["release"],
            "records": len(df)
        },
        "number_of_categories": int(y.nunique()),
        "cross_validation": {
            "method": config["cross_validation"]["method"],
            "n_splits": n_splits,
            "shuffle": shuffle,
            "random_state": random_state
        },
        "metrics": {
            "primary_metric": config["primary_metric"],
            "additional_metric": config["additional_metric"]
        },
        "quality_thresholds": {
            "minimum_macro_f1": minimum_macro_f1,
            "critical_class": critical_class,
            "minimum_critical_class_recall": minimum_critical_recall
        },
        "baseline": {
            "model": config["baseline_model"]["name"],
            "mean_macro_f1": float(baseline_scores.mean()),
            "std_macro_f1": float(baseline_scores.std()),
            "recall_per_category": {
                category: float(baseline_recall[index])
                for index, category in enumerate(categories)
            }
        },
        "candidate": {
            "model": config["candidate_model"]["name"],
            "mean_macro_f1": float(candidate_scores.mean()),
            "std_macro_f1": float(candidate_scores.std()),
            "recall_per_category": candidate_recall_by_category
        },
        "error_analysis": {
            "total_misclassified_records": len(error_records),
            "examples": error_examples
        },
        "quality_gate": quality_gate,
        "selection_decision": decision
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
