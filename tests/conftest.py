import json

import joblib
import pandas as pd
import pytest

from src.churn.data import split_xy
from src.churn.train import ARTIFACTS, REPORTS, main as treinar


@pytest.fixture(scope="session")
def artefatos():
    """Carrega o modelo treinado; treina antes se ainda não existir."""
    if not (ARTIFACTS / "model.joblib").exists():
        treinar()
    m = joblib.load(ARTIFACTS / "model.joblib")
    return {
        "pipeline": m["pipeline"],
        "limiar": m["limiar"],
        "train": pd.read_csv(ARTIFACTS / "train.csv"),
        "test": pd.read_csv(ARTIFACTS / "test.csv"),
        "metricas": json.loads((REPORTS / "metrics.json").read_text()),
    }


@pytest.fixture(scope="session")
def modelo(artefatos):
    return artefatos["pipeline"]


@pytest.fixture(scope="session")
def limiar(artefatos):
    return artefatos["limiar"]


@pytest.fixture(scope="session")
def teste(artefatos):
    return artefatos["test"]


@pytest.fixture(scope="session")
def treino(artefatos):
    return artefatos["train"]


@pytest.fixture(scope="session")
def xy_teste(teste):
    return split_xy(teste)


@pytest.fixture(scope="session")
def proba_teste(modelo, xy_teste):
    X, _ = xy_teste
    return modelo.predict_proba(X)[:, 1]
