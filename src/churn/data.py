"""Carga e limpeza da base de churn (IBM Telco Customer Churn)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "telco_churn.csv"

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige tipos e trata os casos conhecidos da base.

    - TotalCharges vem como texto e tem 11 linhas em branco: são clientes com
      tenure = 0 (ainda não pagaram a primeira fatura), então o valor correto é 0.
    - SeniorCitizen vem como 0/1; viro categoria "Yes"/"No" como as demais.
    - Churn vira 1/0.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def split_xy(df: pd.DataFrame):
    return df[FEATURES], df[TARGET]
