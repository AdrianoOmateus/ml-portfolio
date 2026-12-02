# Relatório de qualidade do modelo de churn

**Modelo:** gradient_boosting · **limiar:** 0.36 · **teste:** 1409 clientes

## Comparação dos modelos (validação cruzada 5-fold, AUC)

| Modelo | AUC média | Desvio |
|---|---|---|
| regressao_logistica | 0.846 | 0.012 |
| random_forest | 0.845 | 0.009 |
| gradient_boosting | 0.848 | 0.013 |

## Desempenho no teste

| Métrica | Valor |
|---|---|
| AUC | 0.843 |
| Precision | 0.570 |
| Recall | 0.698 |
| F1 | 0.627 |
| Churns capturados nos 20% de maior risco | 50% |

## Justiça entre grupos

| Grupo | Valor | Clientes | Taxa de churn | AUC | Recall |
|---|---|---|---|---|---|
| gender | Female | 687 | 28% | 0.841 | 0.679 |
| gender | Male | 722 | 25% | 0.847 | 0.718 |
| SeniorCitizen | No | 1187 | 23% | 0.844 | 0.652 |
| SeniorCitizen | Yes | 222 | 44% | 0.789 | 0.827 |
| Partner | No | 736 | 34% | 0.822 | 0.758 |
| Partner | Yes | 673 | 19% | 0.850 | 0.579 |

## Drift (PSI) — treino × cenário simulado de produção

| Variável | PSI treino×teste | PSI treino×produção simulada | Status |
|---|---|---|---|
| MonthlyCharges | 0.012 | 1.841 | drift |
| tenure | 0.007 | 0.383 | drift |
| TotalCharges | 0.008 | 0.286 | drift |
| Contract | 0.000 | 0.091 | estável |
| OnlineBackup | 0.004 | 0.004 | estável |
| MultipleLines | 0.003 | 0.003 | estável |

Com o drift simulado, a AUC cai de **0.843** para **0.795**: é por isso que o monitoramento existe.
