"""Testes do modelo: desempenho mínimo, justiça entre grupos e robustez.

Os limites abaixo funcionam como portão de qualidade: se um retreino
piorar o modelo, o pipeline falha e a versão não é liberada.
"""
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from src.churn.data import split_xy

# ---------------------------------------------------------------- desempenho
AUC_MINIMA = 0.80
RECALL_MINIMO = 0.60
CAPTURA_TOP20_MINIMA = 0.45  # 20% de maior risco devem conter 45%+ dos churns


def test_auc_acima_do_minimo(xy_teste, proba_teste):
    _, y = xy_teste
    assert roc_auc_score(y, proba_teste) >= AUC_MINIMA


def test_recall_acima_do_minimo(xy_teste, proba_teste, limiar):
    _, y = xy_teste
    assert recall_score(y, proba_teste >= limiar) >= RECALL_MINIMO


def test_modelo_supera_baseline_ingenuo(treino, xy_teste, proba_teste, limiar):
    """O modelo precisa ser bem melhor que 'chutar' pela proporção da base."""
    Xtr, ytr = split_xy(treino)
    X, y = xy_teste
    dummy = DummyClassifier(strategy="stratified", random_state=0).fit(Xtr, ytr)
    f1_dummy = f1_score(y, dummy.predict(X))
    f1_modelo = f1_score(y, proba_teste >= limiar)
    assert f1_modelo > f1_dummy + 0.20


def test_top_20_porcento_concentra_os_cancelamentos(xy_teste, proba_teste):
    _, y = xy_teste
    y = np.asarray(y)
    top = np.argsort(-proba_teste)[: int(len(y) * 0.2)]
    assert y[top].sum() / y.sum() >= CAPTURA_TOP20_MINIMA


def test_metricas_publicadas_batem_com_o_modelo_salvo(artefatos, xy_teste, proba_teste):
    _, y = xy_teste
    assert artefatos["metricas"]["teste"]["auc"] == pytest.approx(
        roc_auc_score(y, proba_teste), abs=1e-4)


# ------------------------------------------------------------------- justiça
@pytest.mark.parametrize("grupo,gap_max", [("gender", 0.05), ("Partner", 0.05),
                                           ("SeniorCitizen", 0.08)])
def test_auc_parecida_entre_grupos(teste, proba_teste, grupo, gap_max):
    """O modelo não pode funcionar muito pior para um grupo de clientes.
    Idosos (SeniorCitizen) têm limite maior e ficam em observação: a base tem
    poucos idosos (16%) e a AUC deles é menor. Ver README."""
    y = teste["Churn"].to_numpy()
    aucs = [roc_auc_score(y[m], proba_teste[m])
            for m in (teste[grupo] == v for v in teste[grupo].unique())]
    assert max(aucs) - min(aucs) <= gap_max


def test_recall_parecido_entre_generos(teste, proba_teste, limiar):
    y = teste["Churn"].to_numpy()
    recalls = [recall_score(y[m], proba_teste[m] >= limiar)
               for m in (teste["gender"] == v for v in ["Male", "Female"])]
    assert abs(recalls[0] - recalls[1]) <= 0.08


# ------------------------------------------------------------------ robustez
def test_invariancia_trocar_genero_quase_nao_muda_o_risco(modelo, xy_teste, proba_teste):
    """Teste de invariância: o gênero não deveria decidir quem vai cancelar."""
    X, _ = xy_teste
    trocado = X.assign(gender=X["gender"].map({"Male": "Female", "Female": "Male"}))
    diff = np.abs(modelo.predict_proba(trocado)[:, 1] - proba_teste)
    assert diff.mean() < 0.02
    assert np.quantile(diff, 0.95) < 0.05


def test_direcional_contrato_de_dois_anos_reduz_o_risco(modelo, xy_teste):
    """Teste direcional: trocar contrato mensal por 2 anos deve reduzir o risco."""
    X, _ = xy_teste
    mensal = X[X["Contract"] == "Month-to-month"]
    antes = modelo.predict_proba(mensal)[:, 1]
    depois = modelo.predict_proba(mensal.assign(Contract="Two year"))[:, 1]
    assert (depois <= antes + 1e-9).mean() >= 0.95


def test_direcional_mais_tempo_de_casa_reduz_o_risco_na_media(modelo, xy_teste, proba_teste):
    X, _ = xy_teste
    mais_tempo = X.assign(tenure=X["tenure"] + 24,
                          TotalCharges=X["TotalCharges"] + 24 * X["MonthlyCharges"])
    novo = modelo.predict_proba(mais_tempo)[:, 1]
    assert novo.mean() < proba_teste.mean() - 0.05
    assert (novo <= proba_teste + 1e-9).mean() >= 0.75


def test_categoria_desconhecida_nao_quebra_a_predicao(modelo, xy_teste):
    X, _ = xy_teste
    novo = X.head(5).assign(PaymentMethod="Pix")
    p = modelo.predict_proba(novo)[:, 1]
    assert np.all((p >= 0) & (p <= 1))


def test_predicao_deterministica(modelo, xy_teste, proba_teste):
    X, _ = xy_teste
    assert np.array_equal(modelo.predict_proba(X)[:, 1], proba_teste)
