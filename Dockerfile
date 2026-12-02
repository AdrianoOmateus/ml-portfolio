# Etapa 1: treina o modelo dentro da imagem (resultado reproduzível)
FROM python:3.12-slim AS treino
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip freeze > /tmp/versoes.txt
COPY data/ data/
COPY src/ src/
RUN python -m src.churn.train

# Etapa 2: imagem final só com o necessário para servir a API
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
COPY --from=treino /tmp/versoes.txt /tmp/versoes.txt
# Mesmas versões do treino: o modelo salvo depende da versão do scikit-learn.
RUN pip install --no-cache-dir -r requirements-api.txt -c /tmp/versoes.txt
COPY src/ src/
COPY api/ api/
COPY --from=treino /app/artifacts/model.joblib /app/artifacts/model_info.json artifacts/
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
