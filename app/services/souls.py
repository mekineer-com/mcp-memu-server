from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from app.config import (
    SoulIdError,
    SoulNameConflictError,
    normalize_sqlite_dsn,
    procedural_db_path,
    sqlite_dir_from_cfg,
    sqlite_file_from_dsn,
    sqlite_path_for_scope,
    validate_soul_id,
)
from app.services.owner import read_owner, validate_user_id
from app.services import soul_state


# Settings writes and replacement share a lock, without blocking other Souls.
_SOUL_DB_LOCKS: dict[tuple[Path, str], Any] = {}
_SOUL_DB_LOCKS_LOCK = threading.Lock()


def soul_db_lock(path: Path) -> Any:
    key = (path.parent.resolve(), path.name.casefold())
    with _SOUL_DB_LOCKS_LOCK:
        return _SOUL_DB_LOCKS.setdefault(key, threading.RLock())


class SoulCreate(BaseModel):
    soul_id: str
    use_existing: StrictBool


class SoulSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mental_health_addon: StrictBool = False


def _read_soul_settings(con: sqlite3.Connection) -> dict[str, Any]:
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'soul_settings'").fetchone():
        return {}
    row = con.execute("SELECT settings FROM soul_settings WHERE id = 1").fetchone()
    return json.loads(row[0]) if row else {}


def _write_soul_settings(con: sqlite3.Connection, settings: dict[str, Any]) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS soul_settings (id INTEGER PRIMARY KEY CHECK (id = 1), settings JSON NOT NULL)")
    con.execute(
        "INSERT INTO soul_settings (id, settings) VALUES (1, ?) "
        "ON CONFLICT(id) DO UPDATE SET settings = excluded.settings",
        (json.dumps(settings),),
    )


def read_soul_settings(path: Path | None) -> dict[str, Any]:
    """Read sparse preferences without creating a database, table or default."""
    if path is None:
        return {}
    with soul_db_lock(path):
        if not path.exists():
            return {}
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
            return _read_soul_settings(con)


def soul_db_identity(path: Path | None) -> tuple[Path, int, int, int] | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        version = con.execute("PRAGMA user_version").fetchone()[0]
    return path, stat.st_dev, stat.st_ino, version


def reset_soul_db(path: Path, archive_path: Path) -> None:
    """Back up and clear contents without unlinking other services' open handles."""
    with soul_db_lock(path):
        user_name = read_soul_name(path)
        settings = read_soul_settings(path)
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as con, con:
            con.execute("PRAGMA foreign_keys=OFF")
            con.execute("BEGIN IMMEDIATE")
            version = con.execute("PRAGMA user_version").fetchone()[0]
            with tempfile.TemporaryDirectory(dir=path.parent) as staging:
                staged = Path(staging) / "backup.db"
                # A different reader sees the committed WAL while this writer excludes changes.
                with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as source:
                    with closing(sqlite3.connect(staged)) as backup:
                        source.backup(backup)
                        backup.execute("PRAGMA journal_mode=DELETE")
                os.link(staged, archive_path)
            for schema, name, kind, *_ in con.execute("PRAGMA table_list").fetchall():
                if schema == "main" and kind in {"table", "virtual"} and (
                    not name.startswith("sqlite_") or name == "sqlite_sequence"
                ):
                    con.execute('DELETE FROM "' + name.replace('"', '""') + '"')  # nosec B608 - quoted schema identifier
            soul_state.ensure_schema(con)
            con.execute("UPDATE soul_state SET user_name = ? WHERE id = 1", (user_name,))
            if settings:
                _write_soul_settings(con, settings)
            # The file identity is unchanged; existing background fences also need this marker.
            con.execute(f"PRAGMA user_version={version + 1}")


def _base_dsn(config: dict[str, Any]) -> str:
    return normalize_sqlite_dsn(str((config.get("storage", {}).get("metadata_store") or {}).get("dsn") or ""))


def _soul_id(value: Any) -> str:
    try:
        return validate_soul_id(value)
    except SoulIdError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _path(config: dict[str, Any], soul_id: str) -> Path:
    try:
        path = sqlite_path_for_scope(config, _base_dsn(config), {"soul_id": soul_id})
    except SoulNameConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if path is None:
        raise RuntimeError("soul_id is required")
    base_path = sqlite_file_from_dsn(_base_dsn(config))
    if base_path is not None and path.resolve() == base_path.resolve():
        raise HTTPException(status_code=409, detail="Soul name is reserved by the base database")
    if path.resolve() == procedural_db_path(config).resolve():
        raise HTTPException(status_code=409, detail="Soul name is reserved by the procedural database")
    if path.is_symlink():
        raise HTTPException(status_code=409, detail="A symlink occupies this soul name")
    if path.exists() and not path.is_file():
        raise HTTPException(status_code=409, detail="A non-file occupies this soul name")
    return path


def publish_soul_db(path: Path, user_name: str, *, settings: dict[str, Any] | None = None) -> bool:
    """Publish the Soul and its immutable human name together."""
    user_name = validate_user_id(user_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        suffix=".tmp",
        delete_on_close=False,
    ) as staged:
        with closing(sqlite3.connect(staged.name)) as con:
            con.execute("PRAGMA user_version=1")
            soul_state.ensure_schema(con)
            con.execute("UPDATE soul_state SET user_name = ? WHERE id = 1", (user_name,))
            if settings:
                _write_soul_settings(con, settings)
            con.commit()
        try:
            os.link(staged.name, path)
        except FileExistsError:
            return False
    return True


def read_soul_name(path: Path | None) -> str:
    """Read existing identity without changing schema or saved state."""
    missing = HTTPException(status_code=409, detail="Soul user name is missing; this database has no persona binding")
    if path is None or not path.is_file() or path.is_symlink():
        raise missing
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
            row = con.execute("SELECT user_name FROM soul_state WHERE id = 1").fetchone()
        if row is None or not isinstance(row[0], str):
            raise missing
        return validate_user_id(row[0])
    except (sqlite3.Error, ValueError) as exc:
        raise missing from exc


def list_souls(config: dict[str, Any]) -> list[str]:
    directory = sqlite_dir_from_cfg(config, _base_dsn(config))
    base_path = sqlite_file_from_dsn(_base_dsn(config))
    procedural_path = procedural_db_path(config).resolve()
    try:
        return sorted(
            path.stem
            for path in directory.iterdir()
            if path.suffix == ".db"
            and not path.is_symlink()
            and path.is_file()
            and (base_path is None or path.resolve() != base_path.resolve())
            and path.resolve() != procedural_path
        )
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise HTTPException(status_code=503, detail="Soul database directory is unavailable") from exc


def create_soul(config: dict[str, Any], body: SoulCreate) -> dict[str, Any]:
    soul_id = _soul_id(body.soul_id)
    owner_id = read_owner(config)
    if owner_id is None:
        raise HTTPException(status_code=409, detail="OpenAlma owner has not been created")
    if owner_id.casefold() == soul_id.casefold():
        raise HTTPException(status_code=422, detail="Soul name must differ from the owner name")
    with soul_db_lock(_path(config, soul_id)):
        path = _path(config, soul_id)
        created = False
        if not path.exists():
            created = publish_soul_db(path, owner_id)
        if not created and not body.use_existing:
            raise HTTPException(
                status_code=409,
                detail={"reason": "existing_exact", "message": "Soul already exists. Use its existing database?"},
            )
        if not created:
            read_soul_name(path)
        return {"soul_id": soul_id, "created": created}


def register_soul_routes(
    app: FastAPI,
    *,
    get_config: Callable[[], dict[str, Any]],
    prefix: str = "",
) -> None:
    @app.get(f"{prefix}/souls")
    def souls() -> dict[str, list[str]]:
        return {"souls": list_souls(get_config())}

    @app.post(f"{prefix}/souls")
    def souls_create(body: SoulCreate) -> dict[str, Any]:
        return create_soul(get_config(), body)

    def settings_path(soul_id: str) -> Path:
        path = _path(get_config(), _soul_id(soul_id))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Soul does not exist")
        read_soul_name(path)
        return path

    @app.get(f"{prefix}/souls/{{soul_id}}/settings")
    def soul_settings(soul_id: str) -> dict[str, Any]:
        with soul_db_lock(_path(get_config(), _soul_id(soul_id))):
            return {"settings": read_soul_settings(settings_path(soul_id))}

    @app.patch(f"{prefix}/souls/{{soul_id}}/settings")
    def soul_settings_patch(soul_id: str, body: SoulSettingsPatch, initialize_only: bool = False) -> dict[str, Any]:
        patch = body.model_dump(exclude_unset=True)
        with soul_db_lock(_path(get_config(), _soul_id(soul_id))):
            path = settings_path(soul_id)
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as con, con:
                con.execute("BEGIN IMMEDIATE")
                saved = _read_soul_settings(con)
                merged = {**patch, **saved} if initialize_only else {**saved, **patch}
                if merged != saved:
                    _write_soul_settings(con, merged)
                return {"settings": merged}

    @app.get(f"{prefix}/souls/{{soul_id}}")
    def soul_metadata(soul_id: str, include_narrative: bool = False) -> dict[str, str]:
        soul_id = _soul_id(soul_id)
        path = _path(get_config(), soul_id)
        metadata = {"soul_id": soul_id, "user_name": read_soul_name(path)}
        if include_narrative:
            # Mutable prose must include committed WAL changes, unlike the write-once binding.
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
                row = con.execute("SELECT narrative_self FROM soul_state WHERE id = 1").fetchone()
            metadata["narrative_self"] = str(row[0] or "") if row else ""
        return metadata
