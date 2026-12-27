
# MCI1014-Assignment3-MLOps

## 1. Project Overview

This project develops a minimum viable MLOps package for a Student Budget Categoriser.

The application uses machine learning to predict the category of a student's transaction based on its description.

The project compares a simple baseline model with a Multinomial Naive Bayes candidate model.

## 2. Project Structure

```text
MCI1014-Assignment3-MLOps/
│
├── .github/
│   └── workflows/
│       └── evaluate.yml
│
├── artifacts/
│   ├── evaluation_results.json
│   ├── inference_contract.json
│   └── model_registry.json
│
├── configs/
│   └── experiment.json
│
├── data/
│   └── controlled_dataset.csv
│
├── models/
│
├── reports/
│
├── src/
│   ├── evaluate.py
│   ├── package_model.py
│   └── predict.py
│
├── tests/
│   └── test_model.py
│
└── requirements.txt
```

## 3. Development Environment

The project uses:

- Python 3.11
- pandas
- scikit-learn
- joblib
- pytest
- GitHub Actions

## 4. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 5. Model Evaluation

Run the evaluation script:

```bash
python src/evaluate.py
```

This script compares the baseline and candidate models using cross-validation.

The evaluation results are saved in:

```text
artifacts/evaluation_results.json
```

## 6. Model Packaging

Run the packaging script:

```bash
python src/package_model.py
```

The script saves the trained model and generates:

- Model artifact
- SHA-256 checksum
- Inference contract
- Model registry record

## 7. Model Prediction

Run the prediction script:

```bash
python src/predict.py
```

The model predicts a budget category from a transaction description.

## 8. Automated Tests

Run the automated tests:

```bash
python -m pytest -v
```

The project includes four tests:

1. Clean model loading test
2. Input-output contract test
3. Minimum model quality test
4. Controlled failure test

## 9. Test Results

The automated tests were executed successfully using GitHub Actions.

Result:

```text
4 passed
```

## 10. Model Selection and Approval

The candidate model achieved a higher Macro F1 score than the baseline model.

However, the candidate model recorded zero recall for the Groceries category during cross-validation.

Therefore, the model is selected as a candidate package but is not approved for production integration.

Human review is required before any budget category prediction is used for decision-making.

## 11. Continuous Integration

GitHub Actions automatically executes the following workflow when changes are pushed to the main branch:

1. Install dependencies
2. Run model evaluation
3. Package the candidate model
4. Execute automated tests
5. Upload model artifacts

## 12. Limitations

The dataset contains only 30 controlled records.

The model may not perform reliably on real-world student transaction descriptions.

Further data collection, testing and validation are required before deployment.
