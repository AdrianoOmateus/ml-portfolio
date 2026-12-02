"""Gera o relatório de qualidade do modelo em Markdown (reports/relatorio_qualidade.md).

No GitHub Actions o mesmo texto vai para o resumo da execução.
Uso: python scripts/relatorio_qualidade.py
"""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quality.drift import relatorio, simular_drift  # noqa: E402
from src.churn.data import CATEGORICAL, NUMERIC, split_xy  # noqa: E402


def main():
    m = joblib.load(ROOT / "artifacts" / "model.joblib")
    pipe, limiar = m["pipeline"], m["limiar"]
    treino = pd.read_csv(ROOT / "artifacts" / "train.csv")
    teste = pd.read_csv(ROOT / "artifacts" / "test.csv")
    met = json.loads((ROOT / "reports" / "metrics.json").read_text())

    X, y = split_xy(teste)
    proba = pipe.predict_proba(X)[:, 1]

    linhas = ["# Relatório de qualidade do modelo de churn", ""]
    linhas += [f"**Modelo:** {met['modelo_escolhido']} · **limiar:** {limiar} · "
               f"**teste:** {met['n_teste']} clientes", ""]

    linhas += ["## Comparação dos modelos (validação cruzada 5-fold, AUC)", "",
               "| Modelo | AUC média | Desvio |", "|---|---|---|"]
    for nome, v in met["comparacao_cv"].items():
        linhas.append(f"| {nome} | {v['auc_cv_media']:.3f} | {v['auc_cv_desvio']:.3f} |")

    t = met["teste"]
    linhas += ["", "## Desempenho no teste", "", "| Métrica | Valor |", "|---|---|",
               f"| AUC | {t['auc']:.3f} |", f"| Precision | {t['precision']:.3f} |",
               f"| Recall | {t['recall']:.3f} |", f"| F1 | {t['f1']:.3f} |",
               f"| Churns capturados nos 20% de maior risco | {t['churn_capturado_top20pct']:.0%} |"]

    linhas += ["", "## Justiça entre grupos", "",
               "| Grupo | Valor | Clientes | Taxa de churn | AUC | Recall |",
               "|---|---|---|---|---|---|"]
    yv = y.to_numpy()
    for g in ["gender", "SeniorCitizen", "Partner"]:
        for v in sorted(teste[g].unique()):
            k = (teste[g] == v).to_numpy()
            linhas.append(
                f"| {g} | {v} | {k.sum()} | {yv[k].mean():.0%} | "
                f"{roc_auc_score(yv[k], proba[k]):.3f} | "
                f"{recall_score(yv[k], proba[k] >= limiar):.3f} |")

    linhas += ["", "## Drift (PSI) — treino × cenário simulado de produção", "",
               "| Variável | PSI treino×teste | PSI treino×produção simulada | Status |",
               "|---|---|---|---|"]
    base = relatorio(treino, teste, NUMERIC, CATEGORICAL).set_index("variavel")
    prod = relatorio(treino, simular_drift(teste), NUMERIC, CATEGORICAL)
    for _, r in prod.head(6).iterrows():
        linhas.append(f"| {r.variavel} | {base.loc[r.variavel, 'psi']:.3f} | "
                      f"{r.psi:.3f} | {r.status} |")

    Xd, yd = split_xy(simular_drift(teste))
    auc_d = roc_auc_score(yd, pipe.predict_proba(Xd)[:, 1])
    linhas += ["", f"Com o drift simulado, a AUC cai de **{t['auc']:.3f}** para "
               f"**{auc_d:.3f}**: é por isso que o monitoramento existe.", ""]

    texto = "\n".join(linhas)
    (ROOT / "reports" / "relatorio_qualidade.md").write_text(texto)
    resumo = os.environ.get("GITHUB_STEP_SUMMARY")
    if resumo:
        with open(resumo, "a") as f:
            f.write(texto + "\n")
    print(texto)


if __name__ == "__main__":
    main()
