"""Monitoramento: o detector de drift precisa acusar mudança real e não gerar alarme falso."""
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from quality.drift import (ATENCAO, ESTAVEL, classificar, psi_categorico,
                           psi_numerico, relatorio, simular_drift)
from src.churn.data import CATEGORICAL, NUMERIC, split_xy


def test_psi_de_uma_distribuicao_com_ela_mesma_e_zero(treino):
    assert psi_numerico(treino["MonthlyCharges"], treino["MonthlyCharges"]) == pytest.approx(0, abs=1e-9)
    assert psi_categorico(treino["Contract"], treino["Contract"]) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("psi,esperado", [(0.05, "estável"), (0.15, "atenção"), (0.40, "drift")])
def test_classificacao_das_faixas_de_psi(psi, esperado):
    assert classificar(psi) == esperado


def test_sem_alarme_falso_entre_treino_e_teste(treino, teste):
    rel = relatorio(treino, teste, NUMERIC, CATEGORICAL)
    assert (rel["psi"] < ESTAVEL).all(), rel.to_string()


def test_drift_simulado_e_detectado(treino, teste):
    rel = relatorio(treino, simular_drift(teste), NUMERIC, CATEGORICAL).set_index("variavel")
    assert rel.loc["MonthlyCharges", "psi"] > ATENCAO
    assert rel.loc["tenure", "psi"] > ATENCAO


def test_categoria_nova_em_producao_aparece_no_psi(treino, teste):
    atual = teste.copy()
    atual.loc[atual.sample(frac=0.3, random_state=1).index, "PaymentMethod"] = "Pix"
    assert psi_categorico(treino["PaymentMethod"], atual["PaymentMethod"]) > ATENCAO


def test_drift_derruba_o_desempenho_motivo_para_monitorar(modelo, teste):
    """Mostra o porquê do monitoramento: com drift, a AUC cai."""
    X, y = split_xy(teste)
    Xd, yd = split_xy(simular_drift(teste))
    auc_normal = roc_auc_score(y, modelo.predict_proba(X)[:, 1])
    auc_drift = roc_auc_score(yd, modelo.predict_proba(Xd)[:, 1])
    assert auc_drift < auc_normal
