# Customer Churn Prediction – Production ML System

## 1. Project Overview

This project develops an end-to-end customer churn prediction
system using machine learning and production-oriented serving.

The system combines data preprocessing, model development,
validation-based threshold optimization, REST API inference,
performance benchmarking and drift monitoring.

## 2. Problem Statement

Customer churn represents the loss of existing customers.

The objective is to identify customers likely to discontinue
their services so that businesses can prioritize retention
interventions.

## 3. Dataset

The project uses the Telco Customer Churn dataset.

- Records: 7,043
- Original features: 20
- Target: Churn
- No Churn: 5,174
- Churn: 1,869
- Churn prevalence: 26.54%

Eleven missing TotalCharges values were identified.
They corresponded to zero-tenure customers and were
handled using the observed business context.

## 4. Data Preparation

- Duplicate and missing-value inspection.
- Target encoding.
- Stratified train-validation-test split.
- Numerical median imputation.
- StandardScaler.
- Categorical most-frequent imputation.
- One-hot encoding with unknown-category handling.
- Training-only preprocessing fit.

Final transformed feature count: 45.

## 5. Model Development

Three models were evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest

Logistic Regression was selected based on validation PR-AUC.

Validation PR-AUC: 0.6314.

The decision threshold was optimized on validation data.

Selected threshold: 0.54.

## 6. Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.7625 |
| Precision | 0.5385 |
| Recall | 0.7473 |
| F1-score | 0.6259 |
| ROC-AUC | 0.8447 |
| PR-AUC | 0.6588 |

## 7. Production API

FastAPI provides:

- GET /health
- POST /predict

Pydantic validation enforces the customer input schema.

The API returns churn probability, predicted class and
decision threshold.

## 8. Performance Benchmark

200 sequential requests were evaluated.

| Metric | Result |
|---|---:|
| p50 latency | 19.289 ms |
| p95 latency | 47.202 ms |
| p99 latency | 61.056 ms |
| Mean latency | 24.196 ms |
| Throughput | 41.318 requests/sec |

These results represent the Google Colab test environment.

## 9. Monitoring and Reliability

Feature drift was evaluated using PSI and KS tests.

All 19 features were classified as low drift in the
evaluated test batch.

A monitoring policy was defined for:
- Feature drift
- Statistical drift
- API latency
- API error rate
- Model recall
- Retraining decisions

Fallback testing confirmed controlled HTTP 503 responses
and successful recovery after simulated model failure.

## 10. Repository Structure

```text
mini-production-churn-ml-system/
├── data/
├── artifacts/
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── app.py
│   └── benchmark.py
├── tests/
│   └── test_api.py
├── reports/
├── requirements.txt
└── README.md
```

## 11. Reproducibility

Install dependencies:

pip install -r requirements.txt

Train the model:

python -m src.train

Evaluate the model:

python -m src.evaluate

Launch the API:

uvicorn serving.app:app --host 0.0.0.0 --port 8000

Run automated tests:

pytest -v

## 12. Limitations

- Benchmarking was performed in Google Colab rather than a
  dedicated production cluster.
- Monitoring used an independent test partition as a
  simulated production batch.
- Actual long-term customer drift has not been observed.
- Extreme input acceptance does not establish prediction
  reliability outside the training distribution.
- Production deployment and live customer integration
  remain separate activities.

## 13. Conclusion

The project demonstrates an end-to-end customer churn
prediction workflow, from data preparation and model
evaluation to API inference, empirical benchmarking,
drift monitoring and failure handling.
