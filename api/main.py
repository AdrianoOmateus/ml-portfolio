"""API de predição de churn (FastAPI).

Rodar localmente:  uvicorn api.main:app --reload
Documentação:      http://localhost:8000/docs
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
INFO_PATH = ROOT / "artifacts" / "model_info.json"
LIMITE_LOTE = 1000

SimNao = Literal["Yes", "No"]
ComInternet = Literal["Yes", "No", "No internet service"]

estado: dict = {}


class Cliente(BaseModel):
    """Dados de um cliente, no mesmo formato da base de treino."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0}})

    gender: Literal["Male", "Female"]
    SeniorCitizen: SimNao
    Partner: SimNao
    Dependents: SimNao
    tenure: int = Field(ge=0, le=120, description="Meses de casa")
    PhoneService: SimNao
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: ComInternet
    OnlineBackup: ComInternet
    DeviceProtection: ComInternet
    TechSupport: ComInternet
    StreamingTV: ComInternet
    StreamingMovies: ComInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: SimNao
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, le=500)
    TotalCharges: float = Field(ge=0)

    @model_validator(mode="after")
    def regras_de_negocio(self):
        # Mesmas regras do contrato de dados (quality/schema.py).
        if self.tenure == 0 and self.TotalCharges != 0:
            raise ValueError("cliente com tenure 0 ainda não foi cobrado: TotalCharges deve ser 0")
        return self


class Predicao(BaseModel):
    probabilidade_cancelamento: float = Field(ge=0, le=1)
    vai_cancelar: bool
    faixa_risco: Literal["baixo", "medio", "alto"]
    versao_modelo: str


class Lote(BaseModel):
    clientes: list[Cliente] = Field(min_length=1, max_length=LIMITE_LOTE)


def faixa(p: float, limiar: float) -> str:
    if p >= max(limiar, 0.6):
        return "alto"
    if p >= limiar:
        return "medio"
    return "baixo"


def carregar_modelo() -> None:
    if not MODEL_PATH.exists():
        estado.clear()
        return
    m = joblib.load(MODEL_PATH)
    estado.update(pipeline=m["pipeline"], limiar=m["limiar"],
                  info=json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {})


@asynccontextmanager
async def lifespan(_app: FastAPI):
    carregar_modelo()
    yield


app = FastAPI(title="API de Churn", version="1.0.0", lifespan=lifespan,
              description="Prevê a probabilidade de um cliente cancelar o serviço.")


def _exigir_modelo():
    if "pipeline" not in estado:
        raise HTTPException(status_code=503, detail="Modelo não carregado. Rode o treino.")


def _prever(clientes: list[Cliente]) -> list[Predicao]:
    _exigir_modelo()
    df = pd.DataFrame([c.model_dump() for c in clientes])
    probas = estado["pipeline"].predict_proba(df)[:, 1]
    limiar = estado["limiar"]
    versao = estado["info"].get("versao", "desconhecida")
    return [Predicao(probabilidade_cancelamento=round(float(p), 4),
                     vai_cancelar=bool(p >= limiar), faixa_risco=faixa(p, limiar),
                     versao_modelo=versao) for p in probas]


@app.get("/health")
def health():
    return {"status": "ok" if "pipeline" in estado else "sem_modelo"}


@app.get("/modelo")
def modelo():
    _exigir_modelo()
    return {**estado["info"], "limiar": estado["limiar"]}


@app.post("/prever", response_model=Predicao)
def prever(cliente: Cliente):
    return _prever([cliente])[0]


@app.post("/prever/lote", response_model=list[Predicao])
def prever_lote(lote: Lote):
    return _prever(lote.clientes)
