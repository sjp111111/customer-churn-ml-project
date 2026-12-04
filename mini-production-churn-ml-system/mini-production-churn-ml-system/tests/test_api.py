
from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)

def valid_customer():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 1026.00
    }

def test_health():
    assert client.get("/health").status_code == 200

def test_valid_prediction():
    assert client.post(
        "/predict", json=valid_customer()
    ).status_code == 200

def test_invalid_category():
    payload = valid_customer()
    payload["gender"] = "Unknown"
    assert client.post(
        "/predict", json=payload
    ).status_code == 422

def test_invalid_tenure():
    payload = valid_customer()
    payload["tenure"] = -5
    assert client.post(
        "/predict", json=payload
    ).status_code == 422
