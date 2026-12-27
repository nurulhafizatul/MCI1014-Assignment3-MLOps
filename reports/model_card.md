
# Model Card: Student Budget Categoriser

## 1. Model Details

- Model name: Student Budget Categoriser
- Model version: 1.0.0
- Model type: Multinomial Naive Bayes
- Framework: scikit-learn
- Task: Text classification
- Developer: MCI1014 Assignment 3

## 2. Intended Use

The model is designed to categorise student budget transaction descriptions into five categories:

- Education
- Entertainment
- Food
- Groceries
- Transport

The model is intended for educational and experimental use.

## 3. Training Data

- Dataset: controlled_dataset.csv
- Dataset release: Assignment 2 controlled dataset v1.0.0
- Number of records: 30
- Number of categories: 5
- Records per category: 6

## 4. Model Evaluation

Evaluation was performed using 5-fold Stratified Cross-Validation.

- Random state: 42
- Baseline: DummyClassifier (most_frequent)
- Candidate: MultinomialNB
- Primary metric: Macro F1
- Critical class: Groceries

| Metric | Baseline | Candidate |
|---|---:|---:|
| Macro F1 | 0.0571 | 0.3907 |

Candidate recall by category:

| Category | Recall |
|---|---:|
| Education | 0.6667 |
| Entertainment | 0.3333 |
| Food | 0.8333 |
| Groceries | 0.0000 |
| Transport | 0.5000 |

## 5. Limitations

- The dataset contains only 30 records.
- The model may not recognise transaction descriptions that differ from the training examples.
- Groceries recall was 0.0000 during cross-validation.
- The model should not be assumed to provide reliable predictions for real financial records.

## 6. Ethical Considerations and Human Oversight

Incorrect categorisation may affect a student's understanding of their spending.

Users should review and correct predictions before using them in financial summaries.

The model should not make financial decisions automatically.

## 7. Quality Gate Decision

The candidate achieved a higher Macro F1 than the baseline.

However, it failed the minimum critical-class recall requirement of 0.50 for Groceries.

Therefore:

- Selection status: REJECTED
- Approval status: NOT_APPROVED
- Deployment recommendation: NO-GO

Further dataset improvement and model evaluation are required before deployment.

## 8. Maintenance

The model should be re-evaluated when new training data becomes available or when model changes are introduced.
