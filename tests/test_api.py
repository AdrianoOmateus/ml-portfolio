"""Testes da API: contrato, validação de entrada, consistência com o modelo e latência."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import LIMITE_LOTE, app, estado
from src.churn.data import FEATURES

EXEMPLO = {
    "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0,
}


@pytest.fixture(scope="module")
def client(artefatos):  # artefatos garante que o modelo foi treinado
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_modelo_informa_versao_e_limiar(client):
    corpo = client.get("/modelo").json()
    assert {"versao", "modelo", "limiar", "auc_teste"} <= corpo.keys()


def test_contrato_da_resposta(client):
    r = client.post("/prever", json=EXEMPLO)
    assert r.status_code == 200
    corpo = r.json()
    assert set(corpo) == {"probabilidade_cancelamento", "vai_cancelar",
                          "faixa_risco", "versao_modelo"}
    assert 0 <= corpo["probabilidade_cancelamento"] <= 1
    assert corpo["faixa_risco"] in {"baixo", "medio", "alto"}


def test_cliente_de_alto_risco_e_de_baixo_risco(client):
    alto = client.post("/prever", json=EXEMPLO).json()
    fiel = {**EXEMPLO, "tenure": 70, "Contract": "Two year", "TotalCharges": 70 * 95.5,
            "PaymentMethod": "Credit card (automatic)", "OnlineSecurity": "Yes",
            "TechSupport": "Yes"}
    baixo = client.post("/prever", json=fiel).json()
    assert alto["faixa_risco"] == "alto" and alto["vai_cancelar"] is True
    assert baixo["faixa_risco"] == "baixo" and baixo["vai_cancelar"] is False


@pytest.mark.parametrize("campo,valor", [
    ("Contract", "Weekly"), ("tenure", -1), ("MonthlyCharges", 0),
    ("gender", "M"), ("tenure", "dois"),
])
def test_entrada_invalida_retorna_422(client, campo, valor):
    r = client.post("/prever", json={**EXEMPLO, campo: valor})
    assert r.status_code == 422


def test_campo_obrigatorio_ausente_retorna_422(client):
    corpo = {k: v for k, v in EXEMPLO.items() if k != "Contract"}
    assert client.post("/prever", json=corpo).status_code == 422


def test_campo_extra_e_recusado(client):
    """Evita que alguém mande, por exemplo, o próprio 'Churn' achando que ajuda."""
    assert client.post("/prever", json={**EXEMPLO, "Churn": "No"}).status_code == 422


def test_regra_de_negocio_tenure_zero_com_cobranca(client):
    r = client.post("/prever", json={**EXEMPLO, "tenure": 0, "TotalCharges": 50})
    assert r.status_code == 422
    assert "tenure 0" in r.text


def test_api_devolve_o_mesmo_que_o_modelo(client, modelo, teste):
    amostra = teste.head(30)
    clientes = amostra[FEATURES].to_dict(orient="records")
    r = client.post("/prever/lote", json={"clientes": clientes})
    assert r.status_code == 200
    api = np.array([p["probabilidade_cancelamento"] for p in r.json()])
    direto = modelo.predict_proba(amostra[FEATURES])[:, 1]
    assert np.allclose(api, direto, atol=1e-4)


def test_lote_vazio_e_lote_acima_do_limite(client):
    assert client.post("/prever/lote", json={"clientes": []}).status_code == 422
    grande = {"clientes": [EXEMPLO] * (LIMITE_LOTE + 1)}
    assert client.post("/prever/lote", json=grande).status_code == 422


def test_latencia_p95_abaixo_de_100ms(client):
    tempos = []
    for _ in range(50):
        t0 = time.perf_counter()
        client.post("/prever", json=EXEMPLO)
        tempos.append(time.perf_counter() - t0)
    assert np.quantile(tempos, 0.95) < 0.100


def test_sem_modelo_responde_503_e_nao_500(client):
    guardado = dict(estado)
    estado.clear()
    try:
        assert client.get("/health").json() == {"status": "sem_modelo"}
        assert client.post("/prever", json=EXEMPLO).status_code == 503
    finally:
        estado.update(guardado)
