"""Treina e compara os modelos, escolhe o melhor e gera métricas e gráficos.

Uso: python -m src.churn.train
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)

from .data import ROOT, TARGET, load_clean, split_xy
from .model import SEED, candidates

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def best_threshold(y_true, proba) -> float:
    """Limiar que maximiza o F1, escolhido só com dados de treino (validação cruzada)."""
    grid = np.arange(0.20, 0.81, 0.01)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))


def lift_top(y_true, proba, frac=0.2) -> float:
    """Que fração de todos os churns está nos `frac` clientes de maior risco."""
    order = np.argsort(-proba)
    top = order[: int(len(order) * frac)]
    return float(np.asarray(y_true)[top].sum() / np.asarray(y_true).sum())


def registrar_mlflow(metricas: dict, pipe, X_train) -> None:
    """Registra o experimento no MLflow (mlflow.db + mlartifacts/), se estiver instalado.
    Para ver: mlflow ui --backend-store-uri sqlite:///mlflow.db"""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        return
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("churn") is None:
        mlflow.create_experiment("churn", artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment("churn")
    with mlflow.start_run(run_name=metricas["modelo_escolhido"]):
        mlflow.log_params({"modelo": metricas["modelo_escolhido"],
                           "limiar": metricas["limiar"], "seed": SEED,
                           "n_treino": metricas["n_treino"]})
        mlflow.log_metrics({f"teste_{k}": v for k, v in metricas["teste"].items()})
        for nome, v in metricas["comparacao_cv"].items():
            mlflow.log_metric(f"cv_auc_{nome}", v["auc_cv_media"])
        mlflow.log_artifacts(str(FIGURES), artifact_path="figuras")
        mlflow.sklearn.log_model(pipe, name="modelo", serialization_format="cloudpickle",
                                 input_example=X_train.head(3).astype({"tenure": float}))


def main() -> dict:
    ARTIFACTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    df = load_clean()
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df[TARGET],
                                         random_state=SEED)
    X_train, y_train = split_xy(train_df)
    X_test, y_test = split_xy(test_df)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparacao = {}
    for nome, pipe in candidates().items():
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        comparacao[nome] = {"auc_cv_media": round(auc.mean(), 4),
                            "auc_cv_desvio": round(auc.std(), 4)}
        print(f"{nome:22s} AUC (CV 5-fold) = {auc.mean():.4f} ± {auc.std():.4f}")

    melhor = max(comparacao, key=lambda k: comparacao[k]["auc_cv_media"])
    pipe = candidates()[melhor]

    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    limiar = best_threshold(y_train, oof)

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= limiar).astype(int)

    metricas = {
        "modelo_escolhido": melhor,
        "limiar": limiar,
        "teste": {
            "auc": round(roc_auc_score(y_test, proba), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "churn_capturado_top20pct": round(lift_top(y_test, proba), 4),
            "taxa_churn_base": round(float(y_test.mean()), 4),
        },
        "comparacao_cv": comparacao,
        "n_treino": int(len(X_train)),
        "n_teste": int(len(X_test)),
    }

    joblib.dump({"pipeline": pipe, "limiar": limiar}, ARTIFACTS / "model.joblib")
    versao = hashlib.sha256((ARTIFACTS / "model.joblib").read_bytes()).hexdigest()[:12]
    info = {"versao": versao, "modelo": melhor, "limiar": limiar,
            "treinado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "auc_teste": metricas["teste"]["auc"]}
    (ARTIFACTS / "model_info.json").write_text(json.dumps(info, indent=2))
    registrar_mlflow(metricas, pipe, X_train)
    train_df.to_csv(ARTIFACTS / "train.csv", index=False)
    test_df.to_csv(ARTIFACTS / "test.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False))

    # Gráficos
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name=melhor)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curva ROC — conjunto de teste")
    fig.tight_layout(); fig.savefig(FIGURES / "roc.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False,
                                            display_labels=["Fica", "Cancela"])
    ax.set_xlabel("Previsto"); ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusão (limiar {limiar})")
    fig.tight_layout(); fig.savefig(FIGURES / "matriz_confusao.png", dpi=120); plt.close(fig)

    imp = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    serie = pd.Series(imp.importances_mean, index=X_test.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    serie.plot.barh(ax=ax, color="#2b7bba")
    ax.set_title("Variáveis mais importantes (permutation importance)")
    ax.set_xlabel("Queda de AUC ao embaralhar")
    fig.tight_layout(); fig.savefig(FIGURES / "importancia.png", dpi=120); plt.close(fig)

    taxa = df.groupby("Contract")[TARGET].mean().sort_values()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    (taxa * 100).plot.bar(ax=ax, color="#d9534f", rot=0)
    ax.set_ylabel("% de cancelamento"); ax.set_xlabel("")
    ax.set_title("Cancelamento por tipo de contrato")
    fig.tight_layout(); fig.savefig(FIGURES / "churn_por_contrato.png", dpi=120); plt.close(fig)

    print(json.dumps(metricas["teste"], indent=2))
    return metricas


if __name__ == "__main__":
    main()
