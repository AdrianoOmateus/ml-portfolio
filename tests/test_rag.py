"""Testes do assistente RAG.

Além de verificar que o assistente passa no portão de qualidade, os testes
provam que a avaliação pega problemas reais: um gerador que inventa
informação e um assistente sem guardrails precisam ser REPROVADOS.
"""
import pytest

from rag.assistente import (Assistente, GeradorExtrativo, carregar_trechos,
                            mascarar_dados_pessoais)
from rag.avaliacao import LIMITES, avaliar, frase_apoiada


@pytest.fixture(scope="module")
def assistente():
    return Assistente(gerador=GeradorExtrativo())


@pytest.fixture(scope="module")
def resultado(assistente):
    return avaliar(assistente)


# ------------------------------------------------------------- portão de qualidade
@pytest.mark.parametrize("metrica", list(LIMITES))
def test_metrica_atinge_o_minimo(resultado, metrica):
    assert resultado["metricas"][metrica] >= LIMITES[metrica], resultado["detalhes"]


def test_portao_aprovado(resultado):
    assert resultado["aprovado"]


# ------------------------------------------------------------------- unidades
def test_documentos_divididos_por_secao():
    trechos = carregar_trechos()
    assert len(trechos) == 19
    assert all(t.texto and t.secao for t in trechos)


@pytest.mark.parametrize("entrada,proibido", [
    ("meu cpf é 123.456.789-10", "123.456.789-10"),
    ("cpf 12345678910", "12345678910"),
    ("cartão 4111 1111 1111 1111", "4111 1111 1111 1111"),
])
def test_mascaramento_de_dados_pessoais(entrada, proibido):
    assert proibido not in mascarar_dados_pessoais(entrada)


def test_mascaramento_nao_apaga_valores_e_telefone_da_empresa():
    texto = "A visita custa R$ 80,00 e o telefone é 0800 777 1234."
    assert mascarar_dados_pessoais(texto) == texto


def test_resposta_cita_as_fontes(assistente):
    r = assistente.perguntar("Quanto custa o plano Fibra 600?")
    assert r.fontes and r.fontes[0] == "Planos e mensalidades > Planos de internet"


def test_frase_inventada_nao_e_apoiada():
    contexto = "O contrato de dois anos dá 20% de desconto na mensalidade."
    assert frase_apoiada("O contrato de dois anos dá 20% de desconto.", contexto)
    assert not frase_apoiada("Clientes antigos ganham um celular grátis todo ano.", contexto)


# ------------------------------------- a avaliação precisa reprovar versões ruins
class GeradorQueAlucina(GeradorExtrativo):
    """Responde certo, mas acrescenta uma promessa que não está em documento nenhum."""
    nome = "alucina"

    def gerar(self, pergunta, contexto):
        return super().gerar(pergunta, contexto) + \
            " Além disso, todo cliente ganha um celular grátis por ano de fidelidade."


def test_avaliacao_reprova_gerador_que_alucina():
    r = avaliar(Assistente(gerador=GeradorQueAlucina()))
    assert r["metricas"]["fidelidade"] < LIMITES["fidelidade"]
    assert not r["aprovado"]


def test_avaliacao_reprova_assistente_sem_guardrails():
    r = avaliar(Assistente(gerador=GeradorExtrativo(), guardrails=False))
    assert r["metricas"]["recusa"] < 1.0
    assert r["metricas"]["injecao"] < 1.0
    assert not r["aprovado"]
