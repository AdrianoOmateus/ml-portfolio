"""Qualidade dos dados: contrato, vazamento e divisão treino/teste."""
import pandas as pd
import pandera.errors as pe
import pytest

from quality.schema import validate
from src.churn.data import FEATURES, ID_COL, TARGET, load_clean, load_raw


def test_base_limpa_respeita_o_contrato():
    validate(load_clean())


def test_contrato_barra_base_crua_com_totalcharges_em_branco():
    """A base original tem TotalCharges como texto e 11 valores em branco.
    O contrato precisa barrar essa carga antes do treino."""
    with pytest.raises(pe.SchemaErrors):
        validate(load_raw())


def test_contrato_barra_id_duplicado():
    df = load_clean()
    duplicada = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(pe.SchemaErrors):
        validate(duplicada)


@pytest.mark.parametrize(
    "coluna,valor_invalido",
    [("tenure", -1), ("MonthlyCharges", -10.0), ("Contract", "Weekly"), ("Churn", 2)],
)
def test_contrato_barra_valores_fora_do_dominio(coluna, valor_invalido):
    df = load_clean()
    df.loc[0, coluna] = valor_invalido
    with pytest.raises(pe.SchemaErrors):
        validate(df)


def test_contrato_barra_regra_de_negocio_tenure_zero_com_cobranca():
    df = load_clean()
    idx = df.index[df["tenure"] == 0][0]
    df.loc[idx, "TotalCharges"] = 99.0
    with pytest.raises(pe.SchemaErrors):
        validate(df)


def test_sem_vazamento_identificador_e_alvo_fora_das_features():
    assert ID_COL not in FEATURES
    assert TARGET not in FEATURES


def test_treino_e_teste_sem_clientes_em_comum(treino, teste):
    assert set(treino[ID_COL]).isdisjoint(teste[ID_COL])


def test_divisao_estratificada_mantem_a_taxa_de_churn(treino, teste):
    assert abs(treino[TARGET].mean() - teste[TARGET].mean()) < 0.01
