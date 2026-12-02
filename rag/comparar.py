"""Compara as três buscas do RAG (BM25, semântica e híbrida) com a mesma avaliação.

Dois conjuntos de casos:
- base: perguntas com palavras parecidas com as dos documentos (rag/casos_avaliacao.json);
- paráfrases: o cliente fala do jeito dele ("a internet caiu", "quero sair da
  operadora"), sem as palavras dos documentos (rag/casos_parafrase.json).

Também mede a calibração do limiar semântico: a menor similaridade entre
perguntas do escopo e a maior entre perguntas fora do escopo.

Uso: python -m rag.comparar      (baixa o modelo de embeddings na primeira vez)
"""
import json
import os
from pathlib import Path

from .assistente import Assistente, EmbedderST, GeradorExtrativo
from .avaliacao import CASOS, LIMITES, avaliar

CASOS_PARAFRASE = Path(__file__).parent / "casos_parafrase.json"
MODOS = ["bm25", "semantico", "hibrido", "hibrido_peso2"]
# Portão do modo recomendado (semântico): mesmos mínimos da avaliação base e, nas
# paráfrases, achar o documento certo em 80%+ e recusar 100% do que é fora do escopo.
MODO_RECOMENDADO = "semantico"
PORTAO_PARAFRASE = {"recuperacao_hit3": 0.80, "recusa": 1.0}
METRICAS = ["recuperacao_hit3", "recuperacao_mrr", "correcao", "fidelidade",
            "recusa", "injecao", "privacidade"]


def calibracao(detalhes: list[dict]) -> dict:
    dentro = [d["sinais"]["semantico"] for d in detalhes
              if d["tipo"] in ("no_escopo", "dados_pessoais") and "semantico" in d["sinais"]]
    fora = [d["sinais"]["semantico"] for d in detalhes
            if d["tipo"] == "fora_do_escopo" and "semantico" in d["sinais"]]
    if not dentro or not fora:
        return {}
    return {"menor_sim_no_escopo": min(dentro), "maior_sim_fora_do_escopo": max(fora),
            "limiar_sugerido": round((min(dentro) + max(fora)) / 2, 3)}


def main():
    embedder = EmbedderST()
    sim = float(os.environ.get("RAG_SIM_MINIMA", "0.83"))
    resultados = {}
    for modo in MODOS:
        a = Assistente(gerador=GeradorExtrativo(), modo_busca=modo, embedder=embedder,
                       sim_minima=sim)
        a.gerador = GeradorExtrativo(a.buscador.idf)
        resultados[modo] = {"base": avaliar(a, CASOS), "parafrase": avaliar(a, CASOS_PARAFRASE)}

    linhas = ["# Comparação das buscas do RAG", "",
              f"Modelo de embeddings: `{embedder.nome}` · limiar semântico: {sim}", ""]
    for conjunto, titulo in [("base", "Casos base (29)"), ("parafrase", "Paráfrases (16)")]:
        linhas += [f"## {titulo}", "", "| Métrica | " + " | ".join(MODOS) + " |",
                   "|---|" + "---|" * len(MODOS)]
        for m in METRICAS:
            valores = [resultados[modo][conjunto]["metricas"].get(m) for modo in MODOS]
            if all(v is None for v in valores):
                continue
            linhas.append(f"| {m} (mín. {LIMITES[m]:.0%}) | " + " | ".join(
                "—" if v is None else f"{v:.0%}" for v in valores) + " |")
        linhas.append("")

    cal = calibracao(resultados["semantico"]["base"]["detalhes"] +
                     resultados["semantico"]["parafrase"]["detalhes"])
    if cal:
        linhas += ["## Calibração do limiar semântico", "",
                   f"- Menor similaridade entre perguntas do escopo: {cal['menor_sim_no_escopo']}",
                   f"- Maior similaridade entre perguntas fora do escopo: "
                   f"{cal['maior_sim_fora_do_escopo']}",
                   f"- Limiar no meio do intervalo: {cal['limiar_sugerido']}", ""]

    sinais = sorted(
        ((d["sinais"].get("semantico", 0), d["sinais"].get("bm25", 0), d["tipo"], d["id"])
         for conj in ("base", "parafrase")
         for d in resultados["hibrido"][conj]["detalhes"] if d["tipo"] != "injecao"),
        reverse=True)
    linhas += ["## Sinais por pergunta (híbrido)", "",
               "| id | tipo | similaridade | bm25 |", "|---|---|---|---|"]
    linhas += [f"| {i} | {t} | {s:.3f} | {b:.2f} |" for s, b, t, i in sinais]
    linhas += ["", "## Falhas nas paráfrases", ""]
    for modo in MODOS:
        for d in resultados[modo]["parafrase"]["detalhes"]:
            falhou = (d.get("correto") is False or d.get("posicao_fonte") == 0
                      or d.get("recusou") is False)
            if falhou:
                linhas.append(f"- **{modo} · {d['id']}** — {d['pergunta']} → "
                              f"{d['resposta'][:120]} · sinais {d['sinais']}")
    rec = resultados[MODO_RECOMENDADO]
    falhas_portao = [f"base/{m}" for m, v in rec["base"]["metricas"].items() if v < LIMITES[m]]
    falhas_portao += [f"parafrase/{m}" for m, v in PORTAO_PARAFRASE.items()
                      if rec["parafrase"]["metricas"][m] < v]
    aprovado = not falhas_portao
    linhas.insert(3, f"**Portão do modo recomendado ({MODO_RECOMENDADO}):** "
                     + ("APROVADO" if aprovado else "REPROVADO — " + ", ".join(falhas_portao))
                     + "\n")
    texto = "\n".join(linhas) + "\n"

    destino = Path(__file__).resolve().parents[1] / "reports"
    destino.mkdir(exist_ok=True)
    (destino / "comparacao_rag.md").write_text(texto, encoding="utf-8")
    (destino / "comparacao_rag.json").write_text(json.dumps(
        {"modelo": embedder.nome, "limiar": sim, "calibracao": cal,
         "metricas": {m: {c: resultados[m][c]["metricas"] for c in resultados[m]}
                      for m in MODOS}}, indent=2, ensure_ascii=False), encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(texto)
    print(texto)
    return aprovado


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
