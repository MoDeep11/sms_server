"""Copy an MLflow SQLite tracking store into an MLflow-initialised PostgreSQL database.

Experiment IDs, run IDs, params, metrics, tags (and every other row) are copied verbatim, so run
artifact URIs (``mlflow-artifacts:/<experiment>/<run>/artifacts``) keep resolving. Re-importing runs
through ``mlflow_campaign`` would create NEW run IDs; this copies the rows instead.

Safety:
  * The SQLite file is opened read-only; use a backup copy anyway.
  * Dry-run by default. ``--apply`` writes everything in ONE transaction and verifies it before commit.
  * Idempotent: rows are inserted with ON CONFLICT DO NOTHING on the primary key, so running twice
    never duplicates (the second run reports 0 inserted). Existing target rows are never updated.
    Therefore migrate into an empty target after the old server has been stopped; see README.
  * Aborts when the schema (alembic revision) differs or when the target already holds foreign
    experiments that would collide.

Target prerequisite: the PostgreSQL database was initialised by an MLflow 3.18.0 server (start the
``mlflow`` service once) so that the schema exists at the same alembic revision.

Usage (inside the mlflow image; credentials come from the MLFLOW_DB_* environment)::

    python /opt/mlflow/migrate_sqlite_to_postgres.py --sqlite /backup/mlflow.db            # dry-run
    python /opt/mlflow/migrate_sqlite_to_postgres.py --sqlite /backup/mlflow.db --apply
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from urllib.parse import quote

from sqlalchemy import MetaData, Table, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

SKIP_TABLES = {"alembic_version"}
# Rows the MLflow server creates by itself when it initialises an empty database. They already exist
# in the target (so they are not overwritten) and only their timestamps legitimately differ.
AUTO_CREATED = {("experiments", (0,)): {"creation_time", "last_update_time"}}
CHUNK = 1000


def postgres_url() -> str:
    env = os.environ
    return (f"postgresql+psycopg2://{quote(env['MLFLOW_DB_USER'], safe='')}:{quote(env['MLFLOW_DB_PASSWORD'], safe='')}"
            f"@{env['MLFLOW_DB_HOST']}:{env.get('MLFLOW_DB_PORT', '5432')}/{quote(env['MLFLOW_DB_NAME'], safe='')}")


def normalise(value):
    """Comparable form of a cell (bool/int/float differences between the engines are irrelevant)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def alembic_revision(connection) -> str | None:
    return connection.execute(text("SELECT version_num FROM alembic_version")).scalar()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sqlite", required=True, help="path to the (backup) mlflow.db")
    parser.add_argument("--apply", action="store_true", help="write to PostgreSQL (default: dry-run)")
    args = parser.parse_args(argv)

    source = create_engine(f"sqlite:///file:{args.sqlite}?mode=ro&uri=true")
    target = create_engine(postgres_url())

    src_meta, dst_meta = MetaData(), MetaData()
    src_meta.reflect(bind=source)
    dst_meta.reflect(bind=target)

    with source.connect() as src, target.connect() as probe:
        src_rev, dst_rev = alembic_revision(src), alembic_revision(probe)
    if src_rev != dst_rev:
        print(f"ABORT: alembic revision differs (sqlite={src_rev}, postgres={dst_rev}); "
              "use the same MLflow version on both sides", file=sys.stderr)
        return 2
    print(f"schema revision {dst_rev} on both sides")

    tables: list[tuple[Table, Table]] = []
    for dst_table in dst_meta.sorted_tables:  # parents before children
        name = dst_table.name
        if name in SKIP_TABLES or name not in src_meta.tables:
            continue
        src_table = src_meta.tables[name]
        if set(src_table.columns.keys()) != set(dst_table.columns.keys()):
            print(f"ABORT: column mismatch in {name}", file=sys.stderr)
            return 2
        tables.append((src_table, dst_table))

    with source.connect() as src, target.connect() as probe:
        experiments = dst_meta.tables["experiments"]
        source_ids = {row[0] for row in src.execute(select(src_meta.tables["experiments"].c.experiment_id))}
        foreign = [row for row in probe.execute(select(experiments.c.experiment_id, experiments.c.name))
                   if row[0] not in source_ids and row[0] != 0]
        if foreign:
            print(f"ABORT: target already holds experiments not in the source: {foreign}", file=sys.stderr)
            return 2

    failures = 0
    with source.connect() as src, target.connect() as dst:
        transaction = dst.begin()
        try:
            for src_table, dst_table in tables:
                total = src.execute(select(func.count()).select_from(src_table)).scalar()
                if total == 0:
                    continue
                inserted = 0
                rows = src.execute(select(src_table)).mappings()
                while chunk := rows.fetchmany(CHUNK):
                    if args.apply:
                        result = dst.execute(pg_insert(dst_table).on_conflict_do_nothing(), [dict(r) for r in chunk])
                        inserted += result.rowcount
                    else:
                        inserted += len(chunk)
                print(f"{dst_table.name:28s} source={total:6d} {'inserted' if args.apply else 'would copy'}={inserted}")

            if args.apply:
                failures += verify(src, dst, tables)
                reset_sequences(dst, [dst_table for _, dst_table in tables])
                if failures:
                    raise RuntimeError(f"{failures} verification failure(s)")
                transaction.commit()
                print("COMMITTED: all rows copied and verified")
            else:
                transaction.rollback()
                print("DRY-RUN: nothing written (use --apply)")
        except Exception as exc:
            transaction.rollback()
            print(f"ROLLED BACK: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    return 0


def verify(src, dst, tables) -> int:
    """Every source row must exist in the target with identical values (compared by primary key)."""
    failures = 0
    for src_table, dst_table in tables:
        pk = [c.name for c in dst_table.primary_key.columns]
        columns = sorted(dst_table.columns.keys())

        def cells(row, key):
            ignored = AUTO_CREATED.get((dst_table.name, key), set())
            return tuple(normalise(row[c]) for c in columns if c not in ignored)

        target_rows = {tuple(normalise(r[c]) for c in pk): r for r in dst.execute(select(dst_table)).mappings()}
        missing = changed = 0
        for r in src.execute(select(src_table)).mappings():
            key = tuple(normalise(r[c]) for c in pk)
            if key not in target_rows:
                missing += 1
            elif cells(target_rows[key], key) != cells(r, key):
                changed += 1
        if missing or changed:
            failures += 1
            print(f"VERIFY FAILED {dst_table.name}: missing={missing} different={changed}", file=sys.stderr)
    print("verification:", "FAILED" if failures else "every source row present with identical values")
    return failures


def reset_sequences(dst, tables) -> None:
    """After inserting explicit IDs, move serial sequences past the maximum so new rows never collide."""
    for table in tables:
        for column in table.primary_key.columns:
            sequence = dst.execute(text("SELECT pg_get_serial_sequence(:t, :c)"),
                                   {"t": f'"{table.name}"', "c": column.name}).scalar()
            if sequence:
                dst.execute(text("SELECT setval(:s, GREATEST((SELECT COALESCE(MAX(%s), 0) FROM \"%s\"), 1))"
                                 % (f'"{column.name}"', table.name)), {"s": sequence})


if __name__ == "__main__":
    sys.exit(main())
