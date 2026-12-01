import numpy as np
import pandas as pd

from churn.data import clean
from churn.features import add_features, build_preprocessor
from churn.train import top_k_capture


def raw_rows():
    base = {
        "customerID": "x", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0,
    }
    return pd.DataFrame([
        {**base, "tenure": 0, "TotalCharges": " ", "Churn": "No"},
        {**base, "tenure": 10, "TotalCharges": "400.0", "Churn": "Yes", "SeniorCitizen": 1},
    ])


def test_clean_handles_blank_total_charges():
    df = clean(raw_rows())
    assert df["TotalCharges"].tolist() == [0.0, 400.0]
    assert df["Churn"].tolist() == [0, 1]
    assert df["SeniorCitizen"].tolist() == ["No", "Yes"]
    assert "customerID" not in df


def test_add_features():
    df = add_features(clean(raw_rows()).drop(columns=["Churn"]))
    assert df["num_services"].tolist() == [3, 3]  # phone, security, tech support
    assert df["avg_monthly_spend"].tolist() == [50.0, 40.0]  # tenure 0 falls back to MonthlyCharges
    assert df["charge_increase"].tolist() == [0.0, 10.0]
    assert df["is_new_customer"].tolist() == [1, 1]


def test_preprocessor_outputs_no_nans():
    X = clean(raw_rows()).drop(columns=["Churn"])
    out = build_preprocessor(X).fit_transform(X)
    assert not np.isnan(out).any()


def test_top_k_capture():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8])
    assert top_k_capture(y, scores, frac=0.2) == 0.5  # top 2 = idx 0 and 9, one churner of two
