"""Feature engineering and preprocessing."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """A handful of features that follow from how a telecom bill works."""
    df = df.copy()
    # how many add-on services the customer pays for
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    # average monthly spend so far vs. what they pay now (price increase signal)
    avg = df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    df["avg_monthly_spend"] = avg.fillna(df["MonthlyCharges"])
    df["charge_increase"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
    # first year is when most people leave
    df["is_new_customer"] = (df["tenure"] <= 12).astype(int)
    return df


NUMERIC = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "avg_monthly_spend", "charge_increase", "is_new_customer",
]


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    categorical = list(X.select_dtypes(exclude="number").columns)
    columns = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FunctionTransformer(add_features)), ("columns", columns)])
