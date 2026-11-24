#!/bin/bash
# Idempotent: creates the MLflow role and database in the EXISTING PostgreSQL only when missing.
# Never drops, truncates or touches other databases. Safe to run any number of times.
# PostgreSQL has no CREATE DATABASE IF NOT EXISTS, so existence is checked and \gexec runs the DDL.
#
# Admin connection: PGHOST/PGPORT/PGUSER/PGPASSWORD (the existing superuser, from the root .env).
# MLflow identity:  MLFLOW_DB_NAME / MLFLOW_DB_USER / MLFLOW_DB_PASSWORD.
set -euo pipefail
: "${MLFLOW_DB_NAME:?}" "${MLFLOW_DB_USER:?}" "${MLFLOW_DB_PASSWORD:?}"

# Values are read inside psql from the environment (not argv) and quoted with %I / %L.
psql -v ON_ERROR_STOP=1 -d postgres <<'SQL'
\set mlflow_db `printenv MLFLOW_DB_NAME`
\set mlflow_user `printenv MLFLOW_DB_USER`
\set mlflow_password `printenv MLFLOW_DB_PASSWORD`

-- Role: create when missing, otherwise only re-sync the password with .env.
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'mlflow_user', :'mlflow_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'mlflow_user')
\gexec
SELECT format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :'mlflow_user', :'mlflow_password')
WHERE EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'mlflow_user')
\gexec

-- Database: create when missing (CREATE DATABASE cannot run inside a transaction block; \gexec is fine).
SELECT format('CREATE DATABASE %I OWNER %I ENCODING ''UTF8''', :'mlflow_db', :'mlflow_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'mlflow_db')
\gexec

-- Only the MLflow role (and superusers) may connect to the MLflow database.
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'mlflow_db') \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'mlflow_db', :'mlflow_user') \gexec
SQL

echo "mlflow-db-init: role '${MLFLOW_DB_USER}' and database '${MLFLOW_DB_NAME}' are ready"
