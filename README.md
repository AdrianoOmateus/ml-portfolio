# Portfólio de Machine Learning — Churn com Qualidade de ML

[![ML - treino e portão de qualidade](https://github.com/AdrianoOmateus/ml-portfolio/actions/workflows/ml.yml/badge.svg)](https://github.com/AdrianoOmateus/ml-portfolio/actions/workflows/ml.yml)

Modelo que prevê **quais clientes de telecom vão cancelar o serviço (churn)**, construído do jeito que um QA constrói: com contrato de dados, portão de qualidade, testes de justiça e robustez e monitoramento de drift rodando no CI a cada push.

> Sou Analista de QA em transição para Machine Learning. Este projeto junta as duas coisas: **construir** um modelo e **provar que ele é confiável** antes de liberar.

## Resultado em uma frase

O modelo encontra **50% de todos os cancelamentos olhando só para os 20% de clientes de maior risco**, com AUC de **0,84** em dados que ele nunca viu. Na prática, a equipe de retenção consegue focar as ligações em 1 a cada 5 clientes e ainda alcançar metade de quem ia sair.

| Métrica (teste, 1.409 clientes) | Valor |
|---|---|
| AUC | 0,843 |
| Recall (cancelamentos encontrados) | 0,698 |
| Precision | 0,570 |
| F1 | 0,627 |
| Churns nos 20% de maior risco | 50% (o acaso daria 20%) |

## Projeto 1 — Modelo ponta a ponta

**Dados:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7.043 clientes, 26,5% cancelaram.

**Etapas:**
1. **Limpeza** (`src/churn/data.py`): `TotalCharges` vem como texto com 11 valores em branco. Investiguei: são clientes com 0 meses de casa, que ainda não foram cobrados. O valor certo é 0, não a média.
2. **Pré-processamento** (`src/churn/model.py`): padronização dos números e one-hot das categorias dentro de um `Pipeline` do scikit-learn, para não vazar informação do teste para o treino.
3. **Comparação de 3 modelos** com validação cruzada estratificada de 5 partes:

| Modelo | AUC média (CV) | Desvio |
|---|---|---|
| Regressão logística | 0,846 | 0,012 |
| Random Forest | 0,845 | 0,009 |
| **Gradient Boosting (escolhido)** | **0,848** | 0,013 |

4. **Limiar de decisão**: em vez do 0,5 padrão, escolhi o limiar que maximiza o F1 (0,36) usando **só os dados de treino** (predições fora da dobra), para não "espiar" o teste.
5. **Explicação**: permutation importance mostra que **tipo de contrato** e **tempo de casa** dominam a decisão, o que bate com o negócio: contrato mensal cancela 43%, contrato de 2 anos cancela 3%.

| | |
|---|---|
| ![Curva ROC](reports/figures/roc.png) | ![Matriz de confusão](reports/figures/matriz_confusao.png) |
| ![Importância das variáveis](reports/figures/importancia.png) | ![Churn por contrato](reports/figures/churn_por_contrato.png) |

## Projeto 2 — Qualidade e testes de ML (o diferencial)

33 testes com **pytest** em três camadas. Se um retreino piorar qualquer uma delas, o pipeline fica vermelho e o modelo não é liberado.

### 1. Dados — `tests/test_dados.py` + `quality/schema.py`
Contrato de dados com **pandera**, igual a um teste de contrato de API:
- tipos, domínios (ex.: `Contract` só aceita 3 valores) e IDs únicos;
- regras de negócio: cliente com 0 meses de casa não pode ter cobrança; o total cobrado precisa ser coerente com a mensalidade;
- o contrato **barra a base crua** (com `TotalCharges` em branco) antes do treino;
- sem vazamento: ID e alvo fora das features, nenhum cliente no treino e no teste ao mesmo tempo, taxa de churn igual nos dois.

### 2. Modelo — `tests/test_modelo.py`
- **Desempenho mínimo:** AUC ≥ 0,80, recall ≥ 0,60 e 20% de maior risco com 45%+ dos churns.
- **Melhor que o acaso:** o F1 precisa superar um classificador "chutador" (`DummyClassifier`) com folga.
- **Justiça entre grupos:** a AUC não pode variar mais que 0,05 entre gêneros e entre quem tem ou não parceiro(a); o recall entre gêneros também é comparado.
- **Invariância:** trocar só o gênero do cliente quase não pode mudar o risco (média < 0,02).
- **Testes direcionais:** trocar contrato mensal por 2 anos deve reduzir o risco em 95%+ dos casos; +24 meses de casa deve reduzir o risco médio.
- **Robustez:** categoria nunca vista (ex.: "Pix") não derruba a predição; mesma entrada dá sempre a mesma saída.

### 3. Monitoramento — `tests/test_drift.py` + `quality/drift.py`
Drift medido com **PSI (Population Stability Index)**, a métrica usada em crédito e risco (< 0,10 estável · 0,10–0,25 atenção · > 0,25 drift).
- **Sem alarme falso:** treino × teste fica estável em todas as variáveis.
- **Detecta drift real:** simulei um cenário de produção com reajuste de 30% nas mensalidades e uma campanha que trouxe muitos clientes novos. O PSI de `MonthlyCharges` sobe para 1,84 e o de `tenure` para 0,38.
- **Por que monitorar:** nesse cenário a AUC do modelo cai de 0,843 para 0,795.

### Achado documentado: clientes idosos
A AUC para clientes idosos é **0,79**, contra **0,84** para os demais. Eles são só 16% da base e cancelam bem mais (44% contra 23%). Em vez de esconder, o teste usa um limite maior para esse grupo (0,08) e o gap fica registrado aqui como **ponto de atenção para a próxima versão** (mais dados de idosos ou um modelo calibrado por grupo).

## Relatório de qualidade no CI
A cada push o GitHub Actions treina, roda o portão de qualidade e publica no resumo da execução o relatório [`reports/relatorio_qualidade.md`](reports/relatorio_qualidade.md), com a comparação dos modelos, as métricas, a tabela de justiça e o drift. O relatório HTML do pytest e o modelo treinado ficam como artefatos.

## Estrutura
```
src/churn/        data.py (carga e limpeza) · model.py (pipelines) · train.py (treino, métricas e gráficos)
quality/          schema.py (contrato de dados) · drift.py (PSI e simulação de produção)
tests/            test_dados.py · test_modelo.py · test_drift.py
scripts/          relatorio_qualidade.py
reports/          metrics.json · relatorio_qualidade.md · figures/
```

## Como executar
```bash
pip install -r requirements.txt
python -m src.churn.train            # treina, compara e salva métricas e gráficos
python -m pytest                     # portão de qualidade (33 testes)
python scripts/relatorio_qualidade.py
```

## Como este projeto foi construído
Usei IA generativa (Claude) como assistente para acelerar a escrita do código e da documentação, por isso ele aparece entre os contribuidores. As decisões são minhas: o problema e a métrica de negócio, os limites do portão de qualidade, os cenários de justiça, robustez e drift e a análise dos resultados.

## Próximos passos
- Servir o modelo em uma API com FastAPI e Docker, com os mesmos testes de contrato.
- Registrar os experimentos no MLflow.
- Calibrar o modelo e tratar o gap de desempenho em clientes idosos.

## Outros projetos
- [qa-portfolio](https://github.com/AdrianoOmateus/qa-portfolio): automação E2E, API, performance, Robot Framework e avaliação de agentes de IA.

## Contato
[LinkedIn](https://www.linkedin.com/in/adriano-mateus-qa/) · adriano_mateus2018@outlook.com
