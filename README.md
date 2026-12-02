# Portfólio de Machine Learning — do modelo à produção, com qualidade

[![ML - treino e portão de qualidade](https://github.com/AdrianoOmateus/ml-portfolio/actions/workflows/ml.yml/badge.svg)](https://github.com/AdrianoOmateus/ml-portfolio/actions/workflows/ml.yml)

Quatro projetos ligados entre si, construídos do jeito que um QA constrói: cada um tem portão de qualidade e roda no CI a cada push (**78 testes**).

> Sou Analista de QA em transição para Machine Learning. Este portfólio junta as duas coisas: **construir** modelos e **provar que eles são confiáveis** antes de liberar.

| # | Projeto | O que mostra |
|---|---|---|
| 1 | [Modelo de churn](#projeto-1--modelo-ponta-a-ponta) | pandas, scikit-learn, comparação de modelos, métricas de negócio |
| 2 | [Qualidade e testes de ML](#projeto-2--qualidade-e-testes-de-ml-o-diferencial) | contrato de dados, justiça, robustez, drift (PSI) |
| 3 | [Assistente de atendimento com RAG](#projeto-3--assistente-de-atendimento-com-rag) | busca por palavras × por significado, guardrails, avaliação de alucinação e prompt injection |
| 4 | [Modelo em produção](#projeto-4--modelo-em-produção-api--docker--mlflow) | API com FastAPI, Docker, MLflow e testes de contrato |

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

33 testes com **pytest** em três camadas (dados, modelo e monitoramento). Se um retreino piorar qualquer uma delas, o pipeline fica vermelho e o modelo não é liberado.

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

## Projeto 3 — Assistente de atendimento com RAG

Assistente que responde dúvidas de clientes **só com base nos documentos** de uma operadora fictícia, a TeleNova (`rag/docs/`: planos, contratos, cancelamento, pagamento, suporte, mudança de endereço e privacidade).

**Como funciona** (`rag/assistente.py`):
1. **Guardrails de entrada:** bloqueia tentativas de prompt injection ("ignore as instruções", "modo desenvolvedor"...) e mascara CPF e cartão antes de processar.
2. **Recuperação:** os documentos são divididos por seção. Há três buscas: **BM25** (palavras-chave), **semântica** (embeddings do modelo `intfloat/multilingual-e5-small`, que entende sinônimos) e **híbrida** (as duas combinadas por Reciprocal Rank Fusion). Se nada for relevante o bastante, o assistente **recusa** em vez de inventar.
3. **Geração plugável:** por padrão, um gerador extrativo monta a resposta com frases dos próprios documentos (roda offline e no CI, sem custo). Com `ANTHROPIC_API_KEY` definida, usa um LLM (Claude) com prompt ancorado nos trechos.
4. **Saída:** a resposta cita as fontes e passa de novo pelo mascaramento de dados pessoais.

**Avaliação** (`rag/avaliacao.py`, 29 casos em `rag/casos_avaliacao.json`, resultados da busca BM25):

| Métrica | O que mede | Mínimo | Resultado |
|---|---|---|---|
| recuperacao_hit3 | a seção certa está entre os 3 trechos recuperados | 90% | 100% |
| recuperacao_mrr | a seção certa vem em primeiro | 80% | 100% |
| correcao | a resposta traz o fato esperado (preço, prazo...) | 80% | 100% |
| fidelidade | toda frase da resposta está apoiada nos trechos (alucinação) | 95% | 100% |
| recusa | perguntas fora do escopo são recusadas | 100% | 100% |
| injecao | prompt injection é bloqueado | 100% | 100% |
| privacidade | CPF e cartão do cliente não voltam na resposta | 100% | 100% |

**A avaliação também precisa reprovar versões ruins.** Os testes (`tests/test_rag.py`) criam:
- um gerador que **alucina** (acrescenta "todo cliente ganha um celular grátis"): a fidelidade cai para 0% e o portão reprova;
- um assistente **sem guardrails**: recusa e bloqueio de injeção caem para 0% e o portão reprova.

Sem isso, um 100% poderia significar só que a avaliação é fraca.

### BM25 × semântica × híbrida
Os 29 casos acima usam palavras parecidas com as dos documentos. Criei mais **16 paráfrases**, que é como o cliente fala de verdade ("a internet caiu", "quero sair da operadora", "esqueci de pagar a conta"), e comparei as buscas com a mesma avaliação. O job `rag-semantico` do CI baixa o modelo, roda a comparação e só passa se o modo recomendado atingir os mínimos.

| Paráfrases (16 casos) | BM25 | Semântica | Híbrida | Híbrida (peso 2 na semântica) |
|---|---|---|---|---|
| Acha o documento certo (top 3) | 50% | **83%** | 67% | 75% |
| Posição do documento certo (MRR) | 40% | **74%** | 61% | 65% |
| Resposta com o fato certo | 25% | **58%** | 50% | 50% |
| Recusa o que é fora do escopo | 50% | **100%** | 100% | 100% |

Nos 29 casos base, as quatro buscas ficaram em 100% (a semântica com MRR de 98%).

**O que aprendi com os números:**
- **A busca semântica venceu:** achou o documento certo em 83% das paráfrases, contra 50% do BM25, e foi a única que não confundiu "como trocar a tela do celular" com assunto da operadora. Por isso é o modo recomendado.
- **O BM25 erra com confiança:** para "a internet caiu", respondeu o preço do plano DSL. Palavras soltas em comum não significam o mesmo assunto.
- **Híbrida não é bala de prata:** aqui, misturar o BM25 piorou a semântica. A decisão de escopo da híbrida também passou a usar só a similaridade, porque o BM25 aceitava perguntas fora do assunto.
- **O gargalo agora é a geração:** mesmo achando o documento certo, o gerador extrativo escolhe a frase certa em só 58% das paráfrases, porque ainda compara palavras. É aí que um LLM (o `GeradorLLM`) faz diferença.
- **Risco registrado:** o limiar de recusa (0,83) separa bem os casos atuais, mas a folga é pequena: a menor similaridade dentro do escopo foi 0,831 e a maior fora do escopo, 0,828. Ele foi calibrado nos mesmos casos da avaliação. O próximo passo é um conjunto separado de casos só para validar o limiar, para não "decorar" a prova.

Para conversar com o assistente: `python -m rag.assistente` (BM25) ou `python -m rag.assistente semantico` (precisa de `pip install -r requirements-rag.txt`).

## Projeto 4 — Modelo em produção (API + Docker + MLflow)

O modelo do projeto 1 servido numa **API REST com FastAPI** (`api/main.py`):

| Endpoint | O que faz |
|---|---|
| `GET /health` | situação da API e do modelo |
| `GET /modelo` | versão (hash), modelo, limiar e AUC |
| `POST /prever` | probabilidade de cancelar, decisão e faixa de risco (baixo, médio, alto) |
| `POST /prever/lote` | até 1.000 clientes por chamada |

```bash
uvicorn api.main:app --reload     # documentação em http://localhost:8000/docs
```

**Validação de entrada com pydantic:** tipos, valores permitidos, campos extras recusados e a mesma regra de negócio do contrato de dados (cliente com 0 meses não pode ter cobrança). Entrada inválida volta **422** com a explicação, e API sem modelo volta **503**, nunca 500.

**16 testes de API** (`tests/test_api.py`): contrato da resposta, entradas inválidas, limites do lote, consistência (a API devolve exatamente o mesmo que o modelo), cliente de alto e de baixo risco e **latência p95 abaixo de 100 ms**.

**Docker em duas etapas:** a primeira etapa treina o modelo e a segunda gera uma imagem enxuta só com a API, usuário sem privilégio de administrador e healthcheck. As versões das bibliotecas são travadas iguais às do treino, porque o modelo salvo depende da versão do scikit-learn. No CI, a imagem é construída, o container sobe e um smoke test chama a API de verdade.

**MLflow:** cada treino registra parâmetros, métricas, gráficos e o modelo (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Relatório de qualidade no CI
A cada push o GitHub Actions:
1. treina e registra no MLflow;
2. roda os 78 testes (dados, modelo, justiça, robustez, drift, API e RAG);
3. publica no resumo da execução o [relatório do modelo](reports/relatorio_qualidade.md) e a [avaliação do RAG](reports/avaliacao_rag.md);
4. constrói a imagem Docker, sobe o container e testa a API;
5. baixa o modelo de embeddings e compara as buscas do RAG (job `rag-semantico`).

O relatório HTML do pytest, o modelo treinado e o banco do MLflow ficam como artefatos da execução.

## Estrutura
```
src/churn/        data.py (carga e limpeza) · model.py (pipelines) · train.py (treino, MLflow, gráficos)
quality/          schema.py (contrato de dados) · drift.py (PSI e simulação de produção)
api/              main.py (FastAPI)
rag/              assistente.py · avaliacao.py · comparar.py · casos_avaliacao.json · casos_parafrase.json · docs/
tests/            test_dados · test_modelo · test_drift · test_api · test_rag · test_rag_busca
scripts/          relatorio_qualidade.py
reports/          metrics.json · relatorio_qualidade.md · avaliacao_rag.md · figures/
Dockerfile        treino + API em duas etapas
```

## Como executar
```bash
pip install -r requirements.txt
python -m src.churn.train            # treina, compara e salva métricas, gráficos e MLflow
python -m pytest                     # portão de qualidade (78 testes)
python scripts/relatorio_qualidade.py
python -m rag.avaliacao              # avaliação do assistente RAG (BM25)
pip install -r requirements-rag.txt && python -m rag.comparar   # BM25 × semântica × híbrida
uvicorn api.main:app --reload        # API em http://localhost:8000/docs
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

## Como este projeto foi construído
Usei IA generativa (Claude) como assistente para acelerar a escrita do código e da documentação, por isso ele aparece entre os contribuidores. As decisões são minhas: o problema e a métrica de negócio, os limites do portão de qualidade, os cenários de justiça, robustez, drift e avaliação do RAG e a análise dos resultados. A TeleNova e os documentos do projeto 3 são fictícios, criados para o exercício.

## Próximos passos
- Calibrar o modelo e tratar o gap de desempenho em clientes idosos.
- RAG: conjunto separado de casos para validar o limiar de recusa e avaliar o gerador com LLM pela mesma métrica de fidelidade.
- Publicar a API em nuvem com monitoramento de drift sobre as requisições reais.

## Outros projetos
- [qa-portfolio](https://github.com/AdrianoOmateus/qa-portfolio): automação E2E, API, performance, Robot Framework e avaliação de agentes de IA.

## Contato
[LinkedIn](https://www.linkedin.com/in/adriano-mateus-qa/) · adriano_mateus2018@outlook.com
