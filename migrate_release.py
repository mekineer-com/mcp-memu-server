#!/usr/bin/env python3
"""Apply one release's rerunnable schema and data migrations to every soul DB."""
from __future__ import annotations

import json
import re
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
from memu.database.sqlite.sqlite import ATOMIC_SPANS_SCHEMA, SQLiteStore
from app.db import json_to_db, sqlite_table_columns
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
    # New Souls can already have Compare and Atomic progressions before their first upgrade.
    connection.execute("""
UPDATE triples SET predicate = 'superseded_by'
WHERE predicate = 'evolved_into' AND subject_kind = 'memory'
  AND coalesce(json_extract(properties, '$.source'), '') NOT IN ('compare', 'atomic')
  AND subject_id IN (SELECT id FROM memory_items WHERE memory_type != 'narrative_self')
""")


def _forward_memory_links(connection: sqlite3.Connection) -> None:
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='triples'").fetchone():
        return
    connection.execute("""
UPDATE triples
SET subject_id = object_id, object_id = subject_id,
    predicate = CASE predicate WHEN 'caused_by' THEN 'causes' WHEN 'shaped_by' THEN 'shapes' END
WHERE subject_kind = 'memory' AND object_kind = 'memory'
  AND predicate IN ('caused_by', 'shaped_by')
""")


def _seed_atomic_spans(connection: sqlite3.Connection) -> None:
    connection.execute(ATOMIC_SPANS_SCHEMA)
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='resources'").fetchone():
        return
    columns = sqlite_table_columns(connection, "conversations")
    if "pending_segment_ids" not in columns or "last_consolidation_at" not in sqlite_table_columns(connection, "soul_state"):
        return
    # Older releases recorded the covered dates in segment filenames, not the run clock.
    days: dict[tuple[str, str], str] = {}
    sql = """
        SELECT r.user_id, r.soul_id, r.local_path FROM resources r
        JOIN conversations c USING (user_id, soul_id, conversation_id)
        WHERE r.modality='conversation' AND r.segment_id IS NOT NULL
          AND r.conversation_id NOT LIKE 'import:%'
          AND NOT EXISTS (SELECT 1 FROM json_each(c.pending_segment_ids) WHERE value=r.segment_id)
          AND julianday(r.created_at) <= (SELECT julianday(last_consolidation_at) FROM soul_state WHERE id=1)
    """
    if "import_state" in columns:
        sql += " AND NOT EXISTS (SELECT 1 FROM json_each(c.import_state, '$.pending_segment_ids') WHERE value=r.segment_id)"
    for uid, sid, path in connection.execute(sql):
        match = re.search(r"(\d{4}-\d{2}-\d{2})(?:_\d+)?\.json$", path)
        if uid and sid and match:
            days[uid, sid] = max(days.get((uid, sid), ""), match[1])
    connection.executemany(
        "INSERT OR IGNORE INTO atomic_reflection_spans VALUES (?, ?, ?)",
        [(uid, sid, day) for (uid, sid), day in days.items()],
    )


def _atomic_filing_review(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(category_items)")}
    if columns and "atomic_pending" not in columns:
        connection.execute("ALTER TABLE category_items ADD COLUMN atomic_pending BOOLEAN NOT NULL DEFAULT 0")


MIGRATIONS: tuple[Migration, ...] = (
    ("2026-10-12-subconscious-insight", _rename_subconscious_insight),
    ("2026-10-12-prior-context-references", _expire_prior_context_prose),
    ("2026-12-24-separate-corrections", _separate_corrections),
    ("2026-12-25-forward-memory-links", _forward_memory_links),
    ("2026-12-25-atomic-reflection-spans", _seed_atomic_spans),
    ("2026-12-25-atomic-filing-review", _atomic_filing_review),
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
