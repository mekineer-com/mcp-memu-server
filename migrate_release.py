#!/usr/bin/env python3
"""Apply one release's rerunnable schema and data migrations to every soul DB."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from app.config import (
    database_config_from_cfg,
    load_config,
    procedural_db_path,
    sqlite_dir_from_cfg,
    sqlite_dsn_from_path,
    sqlite_file_from_dsn,
)
from memu.database.sqlite.sqlite import SQLiteStore
from app.db import json_to_db
from app.services.state import normalize_prior_context


class ReleaseScope(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


Migration = tuple[str, Callable[[sqlite3.Connection], None]]


def _rename_subconscious_insight(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(soul_state)")}
    if "apimw_message_to_self" in columns:
        connection.execute(
            "ALTER TABLE soul_state RENAME COLUMN apimw_message_to_self TO apimw_subconscious_insight"
        )
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_items'"
    ).fetchone():
        connection.execute("""
UPDATE memory_items
SET extra = json_remove(
    json_set(extra, '$.apimw_subconscious_insight', extra -> '$.apimw_message_to_self'),
    '$.apimw_message_to_self'
)
WHERE json_type(extra, '$.apimw_message_to_self') IS NOT NULL
""")


def _expire_prior_context_prose(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(conversations)")}
    if "prior_context" not in columns:
        return
    for conversation_id, raw in connection.execute(
        "SELECT conversation_id, prior_context FROM conversations WHERE prior_context IS NOT NULL"
    ).fetchall():
        try:
            references = normalize_prior_context(json.loads(raw))
        except (ValueError, TypeError):
            references = None
        connection.execute("UPDATE conversations SET prior_context = ? WHERE conversation_id = ?",
                           (json_to_db(references), conversation_id))


def _separate_corrections(connection: sqlite3.Connection) -> None:
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='triples'").fetchone():
        return
    # A newly created Soul may have used Compare before its first release upgrade.
    connection.execute("""
UPDATE triples SET predicate = 'superseded_by'
WHERE predicate = 'evolved_into' AND subject_kind = 'memory'
  AND json_extract(properties, '$.source') IS NOT 'compare'
  AND subject_id IN (SELECT id FROM memory_items WHERE memory_type != 'narrative_self')
""")


MIGRATIONS: tuple[Migration, ...] = (
    ("2026-10-12-subconscious-insight", _rename_subconscious_insight),
    ("2026-10-12-prior-context-references", _expire_prior_context_prose),
    ("2026-12-24-separate-corrections", _separate_corrections),
)


def _initialize_schema(database: Path, embedding_profile: str) -> None:
    store = SQLiteStore(
        dsn=sqlite_dsn_from_path(database),
        scope_model=ReleaseScope,
        embedding_profile=embedding_profile,
    )
    store.close()


def migrate_database(
    database: Path,
    embedding_profile: str,
    migrations: tuple[Migration, ...] = MIGRATIONS,
) -> None:
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS openalma_release_migrations ("
            "migration_id TEXT PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        applied = {
            row[0] for row in connection.execute(
                "SELECT migration_id FROM openalma_release_migrations"
            )
        }
        connection.commit()
        for migration_id, migration in migrations:
            if migration_id in applied:
                continue
            try:
                connection.execute("BEGIN")
                migration(connection)
                connection.execute(
                    "INSERT INTO openalma_release_migrations (migration_id) VALUES (?)",
                    (migration_id,),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
    _initialize_schema(database, embedding_profile)


def soul_databases(config: dict) -> list[Path]:
    metadata = database_config_from_cfg(config)["metadata_store"]
    sqlite_dir = sqlite_dir_from_cfg(config, metadata["dsn"])
    base = sqlite_file_from_dsn(metadata["dsn"])
    procedural = procedural_db_path(config)
    return sorted(
        path for path in sqlite_dir.glob("*.db")
        if not path.name.startswith(".")
        and not path.is_symlink()
        and path.is_file()
        and (base is None or path.resolve() != base.resolve())
        and path.resolve() != procedural.resolve()
    )


def main() -> None:
    config = load_config()
    metadata = database_config_from_cfg(config)["metadata_store"]
    embedding_profile = metadata["embedding_profile"]
    databases = soul_databases(config)
    for database in databases:
        try:
            migrate_database(database, embedding_profile)
        except Exception:
            raise RuntimeError("Soul database migration failed") from None
    print(f"Migrated {len(databases)} soul database(s)")


if __name__ == "__main__":
    main()
