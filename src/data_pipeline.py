
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

NUMERICAL_FEATURES = [
    "SeniorCitizen", "tenure",
    "MonthlyCharges", "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df = df.copy()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].replace("", float("nan")),
        errors="coerce"
    )

    zero_tenure_missing = (
        df["TotalCharges"].isna() & (df["tenure"] == 0)
    )

    df.loc[zero_tenure_missing, "TotalCharges"] = 0.0

    if df["TotalCharges"].isna().any():
        raise ValueError(
            "Unexpected missing TotalCharges values."
        )

    return df

def prepare_features(df):
    df = df.drop(columns=["customerID"])

    y = df["Churn"].map({"No": 0, "Yes": 1})
    X = df.drop(columns=["Churn"])

    if y.isna().any():
        raise ValueError("Unexpected target values.")

    return X, y.astype(int)

def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

def build_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])
