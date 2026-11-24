#!/bin/sh
# Builds the PostgreSQL backend URI from components (so special characters in the password
# are URL-encoded) and passes it through the environment, keeping it out of the process list.
set -eu

: "${MLFLOW_DB_HOST:?}" "${MLFLOW_DB_NAME:?}" "${MLFLOW_DB_USER:?}" "${MLFLOW_DB_PASSWORD:?}"

MLFLOW_BACKEND_STORE_URI="$(python - <<'PY'
import os
from urllib.parse import quote
e = os.environ
print(f"postgresql+psycopg2://{quote(e['MLFLOW_DB_USER'], safe='')}:{quote(e['MLFLOW_DB_PASSWORD'], safe='')}"
      f"@{e['MLFLOW_DB_HOST']}:{e.get('MLFLOW_DB_PORT', '5432')}/{quote(e['MLFLOW_DB_NAME'], safe='')}")
PY
)"
export MLFLOW_BACKEND_STORE_URI MLFLOW_REGISTRY_URI="$MLFLOW_BACKEND_STORE_URI"

# --serve-artifacts: clients upload/download through the server over HTTP (no shared filesystem).
# Experiments get the relative root `mlflow-artifacts:/`, so run artifact URIs stay valid when the
# server is moved to another port/host.
exec mlflow server \
  --host 0.0.0.0 --port 5001 \
  --workers "${MLFLOW_WORKERS:-2}" \
  --serve-artifacts \
  --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION:-file:///mlflow/artifacts}" \
  --default-artifact-root mlflow-artifacts:/ \
  --allowed-hosts "${MLFLOW_ALLOWED_HOSTS:?}" \
  --cors-allowed-origins "${MLFLOW_CORS_ALLOWED_ORIGINS:?}"
