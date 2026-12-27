
import json
from pathlib import Path

import pytest

from src.predict import load_model, predict_category


# Test 1: Clean model loading
def test_model_loading():
    model = load_model()

    assert model is not None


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

    project_root = Path(__file__).resolve().parents[1]

    results_path = (
        project_root / "artifacts" / "evaluation_results.json"
    )

    with open(results_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    candidate_f1 = results["candidate"]["mean_macro_f1"]

    minimum_threshold = 0.30

    assert candidate_f1 >= minimum_threshold


# Test 4: Controlled failure
def test_invalid_input_rejected():

    with pytest.raises(ValueError):
        predict_category("")

    with pytest.raises(TypeError):
        predict_category(123)
