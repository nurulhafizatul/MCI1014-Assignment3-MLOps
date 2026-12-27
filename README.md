# MCI1014 Assignment 3: MLOps

## Student Budget Categoriser

### 1. Project Overview

This project develops and evaluates a machine learning model to categorise student budget transactions based on their descriptions.

The system uses a text classification approach to predict five categories:

- Education
- Entertainment
- Food
- Groceries
- Transport

The project focuses on model evaluation, reproducibility, automated testing, model packaging, and responsible machine learning practices.

### 2. Dataset

The project uses the controlled dataset developed in Assignment 2.

- Dataset: `data/controlled_dataset.csv`
- Dataset release: Assignment 2 controlled dataset v1.0.0
- Total records: 30
- Number of categories: 5
- Records per category: 6
- Random state: 42

### 3. Models

Two models are compared:

| Model | Description |
|---|---|
| Baseline | DummyClassifier using most frequent strategy |
| Candidate | Multinomial Naive Bayes with CountVectorizer |

The experiment uses 5-fold Stratified Cross-Validation.

### 4. Evaluation Results

Macro F1 is used as the primary evaluation metric. Recall for the critical class, Groceries, is also monitored.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Macro F1 | 0.0571 | 0.3907 |
| Groceries Recall | 0.0000 | 0.0000 |

The candidate model achieved a higher Macro F1 score than the baseline. However, it failed the minimum critical-class recall requirement.

### 5. Quality Gate Decision

The project uses the following minimum thresholds:

- Macro F1: 0.30
- Groceries Recall: 0.50
- Candidate Macro F1 must be higher than baseline.

**Final decision: REJECTED**

The candidate model failed the critical-class recall requirement. Therefore, it is not approved for deployment.

This decision demonstrates that a model should not be accepted based only on its overall performance when an important class has poor prediction performance.

### 6. Model Packaging

The packaging process generates:

- `models/budget_categoriser_v1.joblib`
- `artifacts/model_registry.json`
- `artifacts/inference_contract.json`

The model registry records the selection status, approval status, and SHA-256 checksum.

The packaged model is an experimental artifact and is not approved for deployment.

### 7. Automated Testing

Automated tests are implemented using Pytest.

The tests cover:

1. Clean model loading.
2. Input-output contract.
3. Minimum model quality.
4. Controlled quality gate failure.
5. Invalid input handling.

Run the tests using:

```bash
python -m pytest -v
```

### 8. Project Structure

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
│   └── budget_categoriser_v1.joblib
│
├── reports/
│   ├── ai_use_declaration.md
│   ├── model_card.md
│   └── traceability.csv
│
├── src/
│   ├── evaluate.py
│   ├── package_model.py
│   └── predict.py
│
├── tests/
│   └── test_model.py
│
├── requirements.txt
└── README.md
```

### 9. How to Run the Project

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run model evaluation:

```bash
python src/evaluate.py
```

Package the model:

```bash
python src/package_model.py
```

Run automated tests:

```bash
python -m pytest -v
```

Run a sample prediction:

```bash
python src/predict.py
```

### 10. GitHub Actions

The project uses GitHub Actions to automate:

1. Python environment setup.
2. Dependency installation.
3. Model evaluation.
4. Model packaging.
5. Automated testing.
6. Artifact upload.

The workflow is located at:

`.github/workflows/evaluate.yml`

### 11. Responsible MLOps

The model is intended for educational and experimental purposes only.

Its limitations include:

- Small dataset size.
- Limited transaction descriptions.
- Poor recall for the Groceries category.
- Possible incorrect predictions for unseen descriptions.

Human review is required before using any predicted category. The model must not be used to make automatic financial decisions.

Further dataset improvement and model evaluation are required before deployment.

### 12. Deployment Recommendation

**Recommendation: NO-GO**

The candidate model is not recommended for DevOps integration or real-world deployment at this stage because it failed the critical-class recall threshold.

Further improvements and evaluation are required before reconsidering deployment.
