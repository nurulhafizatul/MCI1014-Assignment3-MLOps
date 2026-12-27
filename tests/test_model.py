
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.predict import load_model, predict_category
from src.evaluate import check_quality_gate


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Test 1: Clean model loading
def test_model_loading():

    script = (
        "from src.predict import load_model; "
        "model = load_model(); "
        "assert model is not None"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True
    )

    assert result.returncode == 0, result.stderr


# Test 2: Input-output contract
def test_input_output_contract():

    result = predict_category("Lunch")

    allowed_categories = [
        "Education",
        "Entertainment",
        "Food",
        "Groceries",
        "Transport"
    ]

    assert isinstance(result, str)
    assert result in allowed_categories


# Test 3: Minimum model quality
def test_minimum_model_quality():

    results_path = (
        PROJECT_ROOT / "artifacts" / "evaluation_results.json"
    )

    with open(results_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    candidate_f1 = results["candidate"]["mean_macro_f1"]

    minimum_threshold = results["quality_thresholds"][
        "minimum_macro_f1"
    ]

    assert candidate_f1 >= minimum_threshold
    assert results["quality_gate"]["macro_f1_passed"] is True


# Test 4: Controlled failure - quality gate rejects weak model
def test_quality_gate_rejects_low_critical_recall():

    result = check_quality_gate(
        candidate_macro_f1=0.40,
        critical_recall=0.00,
        baseline_macro_f1=0.10,
        minimum_macro_f1=0.30,
        minimum_critical_recall=0.50
    )

    assert result["macro_f1_passed"] is True
    assert result["critical_recall_passed"] is False
    assert result["better_than_baseline"] is True
    assert result["passed"] is False


# Test 5: Invalid input rejected
def test_invalid_input_rejected():

    with pytest.raises(ValueError):
        predict_category("")

    with pytest.raises(TypeError):
        predict_category(123)
