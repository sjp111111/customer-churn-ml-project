
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)

from src.data_pipeline import (
    load_data, clean_data, prepare_features, split_data
)

ROOT = Path(__file__).resolve().parents[1]

df = clean_data(
    load_data(ROOT / "data" / "Telco-Customer-Churn.csv")
)

X, y = prepare_features(df)

_, _, X_test, _, _, y_test = split_data(X, y)

model = joblib.load(
    ROOT / "artifacts" / "churn_model_pipeline.joblib"
)

with open(ROOT / "artifacts" / "model_config.json") as f:
    config = json.load(f)

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= config["decision_threshold"]
).astype(int)

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions),
    "Recall": recall_score(y_test, predictions),
    "F1": f1_score(y_test, predictions),
    "ROC_AUC": roc_auc_score(y_test, probabilities),
    "PR_AUC": average_precision_score(y_test, probabilities)
}

print("FINAL TEST METRICS")
print(pd.Series(metrics).round(4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, predictions))

pd.DataFrame([metrics]).to_csv(
    ROOT / "reports" / "test_metrics.csv",
    index=False
)
