# MLflow 3.18.0 Tracking Server, isolated from the AI training environment.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/mlflow

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Non-root user; the artifact dir is created and chowned here so a fresh named volume inherits it.
RUN useradd --uid 10001 --create-home --home-dir /home/mlflow mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

COPY --chmod=0755 entrypoint.sh /usr/local/bin/mlflow-entrypoint
COPY migrate_sqlite_to_postgres.py /opt/mlflow/migrate_sqlite_to_postgres.py

USER mlflow
WORKDIR /mlflow
EXPOSE 5001

ENTRYPOINT ["mlflow-entrypoint"]
