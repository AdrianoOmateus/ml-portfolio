"""Detecção de drift de dados com PSI (Population Stability Index).

Regra usual de mercado (crédito e risco):
    PSI < 0,10  -> estável
    0,10 a 0,25 -> atenção
    PSI > 0,25  -> drift relevante: investigar e considerar retreinar
"""
import numpy as np
import pandas as pd

ESTAVEL, ATENCAO = 0.10, 0.25
EPS = 1e-6


def psi_numerico(ref: pd.Series, atual: pd.Series, bins: int = 10) -> float:
    cortes = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    r = np.histogram(ref, cortes)[0] / len(ref)
    a = np.histogram(atual, cortes)[0] / len(atual)
    r, a = np.clip(r, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - r) * np.log(a / r)))


def psi_categorico(ref: pd.Series, atual: pd.Series) -> float:
    cats = set(ref.unique()) | set(atual.unique())
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    a = atual.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    return float(np.sum((a - r) * np.log(a / r)))


def classificar(psi: float) -> str:
    if psi < ESTAVEL:
        return "estável"
    if psi <= ATENCAO:
        return "atenção"
    return "drift"


def relatorio(ref: pd.DataFrame, atual: pd.DataFrame, numericas, categoricas) -> pd.DataFrame:
    linhas = []
    for c in numericas:
        linhas.append((c, "numérica", psi_numerico(ref[c], atual[c])))
    for c in categoricas:
        linhas.append((c, "categórica", psi_categorico(ref[c], atual[c])))
    out = pd.DataFrame(linhas, columns=["variavel", "tipo", "psi"])
    out["status"] = out["psi"].map(classificar)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def simular_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Cenário de produção: reajuste de 30% nas mensalidades e uma campanha que
    trouxe muitos clientes novos em contrato mensal."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.30
    novos = rng.random(len(d)) < 0.35
    d.loc[novos, "Contract"] = "Month-to-month"
    d.loc[novos, "tenure"] = rng.integers(0, 4, novos.sum())
    d["TotalCharges"] = np.where(d["tenure"] == 0, 0.0, d["tenure"] * d["MonthlyCharges"])
    return d
