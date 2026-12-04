
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

from src.data_pipeline import (
    load_data, clean_data, prepare_features,
    split_data, build_preprocessor
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

df = clean_data(load_data(DATA_PATH))
X, y = prepare_features(df)

X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

models = {
    "Dummy Classifier": DummyClassifier(strategy="prior"),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_split=5,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []
fitted_models = {}

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(y_val, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities)
    })

    fitted_models[name] = pipeline

results_df = pd.DataFrame(results).sort_values(
    "PR_AUC", ascending=False
)

print("VALIDATION MODEL COMPARISON")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_pipeline = fitted_models[best_name]

val_probabilities = best_pipeline.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.arange(0.10, 0.91, 0.01):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": float(threshold),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        )
    })

best_threshold = max(
    threshold_results,
    key=lambda item: item["f1"]
)["threshold"]

joblib.dump(
    best_pipeline,
    ARTIFACT_DIR / "churn_model_pipeline.joblib"
)

config = {
    "model_name": best_name,
    "decision_threshold": best_threshold,
    "positive_class": 1,
    "negative_class": 0,
    "random_state": 42
}

with open(ARTIFACT_DIR / "model_config.json", "w") as f:
    json.dump(config, f, indent=4)

feature_names = best_pipeline.named_steps[
    "preprocessor"
].get_feature_names_out().tolist()

with open(ARTIFACT_DIR / "feature_names.json", "w") as f:
    json.dump(feature_names, f, indent=4)

results_df.to_csv(
    ROOT / "reports" / "validation_model_comparison.csv",
    index=False
)

print("\nSELECTED MODEL:", best_name)
print("SELECTED THRESHOLD:", best_threshold)
print("MODEL ARTIFACTS SAVED")
