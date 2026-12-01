"""Loading and cleaning the IBM Telco Customer Churn dataset."""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_PATH = Path("data/telco_churn.csv")
TARGET = "Churn"


def download(path: Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(DATA_URL, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the few known problems in the raw file.

    - TotalCharges is stored as text and is blank for 11 brand-new customers
      (tenure 0). They haven't been billed yet, so 0 is the honest value.
    - SeniorCitizen is 0/1 while every other yes/no column is text; make it text too.
    - The target becomes 0/1.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def load(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(download(path)))


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified split so both parts keep the same churn rate (~26.5%)."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
