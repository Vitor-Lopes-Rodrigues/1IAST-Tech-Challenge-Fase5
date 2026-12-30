# syntax=docker/dockerfile:1
#
# Imagens do projeto Passos Mágicos (multi-stage). O pipeline em si roda no Databricks
# (Spark, Unity Catalog, MLflow, Model Serving); o Docker padroniza tudo que roda FORA dele:
#
#   testes  → roda a suíte pytest (regras da silver, validação de entrada, monitoramento)
#   cliente → cliente REST que consome o endpoint de Model Serving
#   bundle  → Databricks CLI para validar/publicar o bundle (Jobs + painel)
#
# Uso: docker compose run --rm testes   (veja docker-compose.yml)
# Nenhuma credencial entra na imagem: host e token vêm do arquivo .env em tempo de execução.

ARG PYTHON_VERSION=3.13

# ---------------------------------------------------------------------------
# base: Python + bibliotecas de dados (versões fixas = mesmas do ambiente local)
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN pip install \
        pandas==3.1.1 \
        numpy==2.5.5 \
        scikit-learn==1.9.1
# Código compartilhado por todas as imagens
COPY src/ src/

# ---------------------------------------------------------------------------
# testes: docker compose run --rm testes
# ---------------------------------------------------------------------------
FROM base AS testes
RUN pip install pytest==9.2.0
COPY pytest.ini .
COPY tests/ tests/
RUN useradd --create-home app && chown -R app /app
USER app
CMD ["pytest", "-q"]

# ---------------------------------------------------------------------------
# cliente: docker compose run --rm cliente --aluno exemplos/aluno_ficticio.json
# ---------------------------------------------------------------------------
FROM base AS cliente
RUN pip install \
        requests==2.34.2 \
        databricks-sdk==0.179.0 \
        mlflow-skinny==3.19.0
COPY scripts/ scripts/
COPY exemplos/ exemplos/
RUN useradd --create-home app && chown -R app /app
USER app
ENTRYPOINT ["python", "scripts/cliente_rest.py"]
# Sem argumentos: só valida o aluno de exemplo (não precisa de credenciais)
CMD ["--aluno", "exemplos/aluno_ficticio.json", "--somente-validar"]

# ---------------------------------------------------------------------------
# bundle: Databricks CLI fixado e com checksum verificado
# docker compose run --rm bundle bundle validate
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS bundle
ARG DATABRICKS_CLI_VERSION=1.32.0
ARG DATABRICKS_CLI_SHA256=78834faf550f393cc3d9e27962e0f45cf562c5b28a173f9ce446e981bd8ee466
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl unzip git \
 && curl -fsSL -o /tmp/cli.zip \
      "https://github.com/databricks/cli/releases/download/v${DATABRICKS_CLI_VERSION}/databricks_cli_${DATABRICKS_CLI_VERSION}_linux_amd64.zip" \
 && echo "${DATABRICKS_CLI_SHA256}  /tmp/cli.zip" | sha256sum -c - \
 && unzip -q /tmp/cli.zip databricks -d /usr/local/bin \
 && rm /tmp/cli.zip \
 && apt-get purge -y curl unzip && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home app
USER app
# O repositório é montado em /repo pelo docker-compose (o bundle precisa dos arquivos atuais)
WORKDIR /repo
ENTRYPOINT ["databricks"]
CMD ["--version"]
