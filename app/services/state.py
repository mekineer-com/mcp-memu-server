from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.db import (
    json_from_db,
    json_to_db,
    merge_unique_text_lists,
    normalize_text_list,
    sqlite_connect,
    sqlite_ensure_conversation_state_schema,
    sqlite_ensure_nonempty,
)
from app.services.conversation_id import canonical_conversation_id
from app.services import soul_state as _soul_state


_MISSING = object()


def normalize_prior_context(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("prior_context must be a list of memory references or null")
    normalized = []
    for reference in value:
        if not isinstance(reference, dict) or not isinstance(reference.get("id"), str) or not reference["id"].strip():
            raise ValueError("prior_context references require a nonempty id")
        if reference.keys() - {"id", "via_graph", "shaped_by", "memory_type", "domain"}:
            raise ValueError("prior_context stores references, not memory prose")
        for field in ("via_graph", "memory_type", "domain"):
            if field in reference and not isinstance(reference[field], str):
                raise ValueError(f"prior_context {field} must be text")
        reference = {**reference, "id": reference["id"].strip()}
        if "memory_type" in reference:
            reference["memory_type"] = reference["memory_type"].strip()
            if reference["memory_type"] != "procedural":
                raise ValueError("prior_context memory_type only identifies procedural references")
        if "domain" in reference:
            if reference.get("memory_type") != "procedural":
                raise ValueError("prior_context domain is only for procedural references")
            reference["domain"] = reference["domain"].strip()
        if reference.get("memory_type") == "procedural" and not reference.get("domain", "").strip():
            raise ValueError("procedural prior_context requires a domain")
        shaped_by = reference.get("shaped_by")
        if shaped_by is not None and (
            not isinstance(shaped_by, dict) or shaped_by.keys() != {"id", "predicate"}
            or any(not isinstance(shaped_by.get(field), str) or not shaped_by[field].strip() for field in ("id", "predicate"))
        ):
            raise ValueError("prior_context shaped_by requires an id and predicate")
        if shaped_by is not None:
            reference["shaped_by"] = {field: shaped_by[field].strip() for field in ("id", "predicate")}
        normalized.append(reference)
    return normalized


def normalize_import_state(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("import_state must be an object or null")
    end, cursor = value.get("history_end_index"), value.get("memorize_cursor")
    if type(end) is not int or type(cursor) is not int or not -1 <= cursor < end:
        raise ValueError("import_state requires a nonnegative history end and a cursor within that range")
    if value.get("stage") not in {"memorize", "consolidation", "complete"}:
        raise ValueError("import_state has an invalid stage")
    if value.get("error") is not None and not isinstance(value["error"], str):
        raise ValueError("import_state error must be text or null")
    if value.get("ordinary_waiting") is not None and not isinstance(value["ordinary_waiting"], str):
        raise ValueError("import_state ordinary_waiting must be text or null")
    return {**value, "pending_segment_ids": normalize_text_list(value.get("pending_segment_ids"))}


def _row_value(row: Any, key: str) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return _MISSING


def effective_digest_cursor_from_row(row: Any) -> int:
    if row is None:
        return -1
    last_memorize_at = _row_value(row, "last_memorize_at")
    if last_memorize_at is _MISSING:
        raise KeyError("last_memorize_at")
    if not last_memorize_at:
        return -1
    digest_cursor = _row_value(row, "digest_cursor")
    if digest_cursor is _MISSING:
        raise KeyError("digest_cursor")
    return int(digest_cursor or 0)


def memorize_chat_from_row(row: Any) -> bool:
    if row is None:
        return True
    raw = _row_value(row, "memorize_chat")
    if raw is _MISSING:
        raise KeyError("memorize_chat")
    return True if raw is None else bool(int(raw))


def conversation_state_from_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    digest_cursor = int(row["digest_cursor"] or 0)
    prior_context = normalize_prior_context(json.loads(row["prior_context"])) if row["prior_context"] is not None else None
    return {
        "conversation_id": row["conversation_id"],
        "soul_id": row["soul_id"],
        "user_id": row["user_id"],
        "memorize_chat": memorize_chat_from_row(row),
        "digest_cursor": max(-1, digest_cursor),
        "digest_cursor_source_message_id": (
            str(row["digest_cursor_source_message_id"] or "").strip() or None
        ),
        "digest_cursor_ts": (
            int(row["digest_cursor_ts"]) if row["digest_cursor_ts"] is not None else None
        ),
        "rolling_summary": (
            (str(row["rolling_summary"] or "").strip() or None)
            if "rolling_summary" in row.keys()
            else None
        ),
        "rolling_summary_cursor_id": (
            int(row["rolling_summary_cursor_id"])
            if "rolling_summary_cursor_id" in row.keys() and row["rolling_summary_cursor_id"] is not None
            else None
        ),
        "rolling_summary_cursor_source_message_id": (
            str(row["rolling_summary_cursor_source_message_id"] or "").strip() or None
        ),
        "rolling_summary_cursor_ts": (
            int(row["rolling_summary_cursor_ts"])
            if row["rolling_summary_cursor_ts"] is not None
            else None
        ),
        "rolling_summary_updated_at": row["rolling_summary_updated_at"] if "rolling_summary_updated_at" in row.keys() else None,
        "prior_context": prior_context,
        "pending_segment_ids": normalize_text_list(row["pending_segment_ids"]),
        "import_state": normalize_import_state(json_from_db(row["import_state"])),
        "last_memorize_at": row["last_memorize_at"],
        "last_display_segment_start_index": (
            int(row["last_display_segment_start_index"])
            if "last_display_segment_start_index" in row.keys() and row["last_display_segment_start_index"] is not None
            else None
        ),
        "last_display_segment_end_index": (
            int(row["last_display_segment_end_index"])
            if "last_display_segment_end_index" in row.keys() and row["last_display_segment_end_index"] is not None
            else None
        ),
        "last_display_segment_at": row["last_display_segment_at"] if "last_display_segment_at" in row.keys() else None,
        "updated_at": row["updated_at"],
        "undo_snapshot": json_from_db(row["undo_snapshot"]),
        "last_background_error": row["last_background_error"] if "last_background_error" in row.keys() else None,
        "last_background_error_at": row["last_background_error_at"] if "last_background_error_at" in row.keys() else None,
        "atomic_session_started_at": row["atomic_session_started_at"] if "atomic_session_started_at" in row.keys() else None,
        "atomic_session_ended_at": row["atomic_session_ended_at"] if "atomic_session_ended_at" in row.keys() else None,
        "atomic_send_conversation": row["atomic_send_conversation"] if "atomic_send_conversation" in row.keys() else None,
        "atomic_native_session_id": row["atomic_native_session_id"] if "atomic_native_session_id" in row.keys() else None,
        "atomic_native_workspace": row["atomic_native_workspace"] if "atomic_native_workspace" in row.keys() else None,
        "atomic_native_turn": json_from_db(row["atomic_native_turn"]) if "atomic_native_turn" in row.keys() else None,
    }


def conversation_state_row(
    con: sqlite3.Connection,
    conversation_id: str,
    *,
    user_id: str | None = None,
    soul_id: str | None = None,
    owner_only: bool = False,
) -> sqlite3.Row | None:
    cid = canonical_conversation_id(conversation_id)
    columns = "soul_id, user_id" if owner_only else (
        "conversation_id, soul_id, user_id, memorize_chat, digest_cursor, "
        "digest_cursor_source_message_id, digest_cursor_ts, "
        "rolling_summary, rolling_summary_cursor_id, "
        "rolling_summary_cursor_source_message_id, rolling_summary_cursor_ts, "
        "rolling_summary_updated_at, prior_context, "
        "pending_segment_ids, import_state, last_memorize_at, "
        "last_display_segment_start_index, last_display_segment_end_index, last_display_segment_at, "
        "updated_at, undo_snapshot, "
        "last_background_error, last_background_error_at, "
        "atomic_session_started_at, atomic_session_ended_at, "
        "atomic_send_conversation, "
        "atomic_native_session_id, atomic_native_workspace, atomic_native_turn"
    )
    row = con.execute(
        f"SELECT {columns} FROM conversations WHERE conversation_id = ? LIMIT 1",
        (cid,),
    ).fetchone()
    if row is not None:
        actual_user = str(row["user_id"] or "").strip() or None
        actual_soul = str(row["soul_id"] or "").strip() or None
        if (
            user_id is not None and actual_user != (str(user_id).strip() or None)
        ) or (
            soul_id is not None and actual_soul != (str(soul_id).strip() or None)
        ):
            raise HTTPException(status_code=409, detail="Conversation belongs to another owner")
    return row


def conversation_state_empty(
    conversation_id: str,
    soul_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    cid = canonical_conversation_id(conversation_id)
    return {
        "conversation_id": cid,
        "soul_id": soul_id,
        "user_id": user_id,
        "memorize_chat": True,
        "digest_cursor": 0,
        "digest_cursor_source_message_id": None,
        "digest_cursor_ts": None,
        "rolling_summary": None,
        "rolling_summary_cursor_id": None,
        "rolling_summary_cursor_source_message_id": None,
        "rolling_summary_cursor_ts": None,
        "rolling_summary_updated_at": None,
        "prior_context": None,
        "pending_segment_ids": [],
        "import_state": None,
        "last_memorize_at": None,
        "last_display_segment_start_index": None,
        "last_display_segment_end_index": None,
        "last_display_segment_at": None,
        "updated_at": None,
        "undo_snapshot": None,
        "last_background_error": None,
        "last_background_error_at": None,
        "atomic_session_started_at": None,
        "atomic_session_ended_at": None,
        "atomic_send_conversation": None,
        "atomic_native_session_id": None,
        "atomic_native_workspace": None,
        "atomic_native_turn": None,
    }


def patch_memorize_failure(
    con: sqlite3.Connection, replacement: Any = _MISSING, *,
    segment_work: Mapping[str, str] | None = None, finish: bool = False,
    resolve_source_checkpoint: Callable[[str, str], int | None] | None = None,
    expected_failure: Any = _MISSING,
) -> Any:
    current = _soul_state.read(con).get("memorize_failure")
    work = dict((current or {}).get("segment_work") or {})
    if segment_work is not None:
        if current is None:
            raise RuntimeError("Segment publication requires a Memorize failure record")
        work.update(segment_work)
    if finish:
        if any(phase != "review" for phase in work.values()):
            raise RuntimeError("Memorize dedupe is still unfinished")
        work.clear()
    if replacement is None:
        if work:
            raise RuntimeError("Memorize postprocessing is still unfinished")
        # Phase publication changes the work ledger, not the failure being completed.
        if current is None or expected_failure is _MISSING or (
            {key: value for key, value in current.items() if key != "segment_work"}
            == {key: value for key, value in (expected_failure or {}).items() if key != "segment_work"}
        ):
            return None
        replacement = _MISSING
    updated = {**(current or {}), **({} if replacement is _MISSING else replacement)}
    if current:
        updated["conversation_id"] = current["conversation_id"]
        targets = dict(current["targets"])
        for cid, target in updated["targets"].items():
            old = targets.get(cid)
            if old is None:
                targets[cid] = target
                continue
            if old == target:
                continue
            old_position, new_position = old.get("cursor"), target.get("cursor")
            if old.get("source_message_id") or target.get("source_message_id"):
                if resolve_source_checkpoint is None or not (
                    old.get("source_message_id") and target.get("source_message_id")
                ):
                    continue
                old_position = resolve_source_checkpoint(cid, old["source_message_id"])
                new_position = resolve_source_checkpoint(cid, target["source_message_id"])
            if old_position is not None and new_position is not None and new_position >= old_position:
                targets[cid] = target
        updated["targets"] = targets
        updated["paused"] = bool(current["paused"] or updated["paused"])
    if work:
        updated["segment_work"] = work
    else:
        updated.pop("segment_work", None)
    return updated


def write_conversation_state(
    conversation_id: str,
    *,
    sqlite_current_path: Callable[[str | None, str | None], Path | None],
    soul_id: str | None = None,
    user_id: str | None = None,
    updates: Mapping[str, Any] | None = None,
    connection: sqlite3.Connection | None = None,
    resolve_source_checkpoint: Callable[[str, str], int | None] | None = None,
) -> tuple[dict[str, Any], Path]:
    cid = canonical_conversation_id(conversation_id)
    if not cid:
        raise HTTPException(status_code=400, detail="conversation_id is required")

    scoped_soul = str(soul_id or "").strip() or None
    scoped_user = str(user_id or "").strip() or None

    db_path: Path | None = sqlite_current_path(scoped_user, scoped_soul) if scoped_soul else None
    existing_state: dict[str, Any] | None = None
    if db_path is None:
        raise HTTPException(status_code=400, detail="soul_id is required")

    owns_connection = connection is None
    raw_updates = dict(updates) if updates else {}
    if "prior_context" in raw_updates:
        try:
            raw_updates["prior_context"] = normalize_prior_context(raw_updates["prior_context"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    patch_import = any(key in raw_updates for key in (
        "import_memorize_cursor", "append_import_pending_segment_ids", "import_error", "import_stage", "import_ordinary_waiting",
        "import_segment_work"))
    patch_failure = "memorize_failure" in raw_updates or "memorize_segment_work" in raw_updates
    if owns_connection:
        sqlite_ensure_nonempty(db_path)
    con = connection or sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        if owns_connection:
            sqlite_ensure_conversation_state_schema(con)
            if patch_import or patch_failure:
                con.execute("BEGIN IMMEDIATE")

        if existing_state is None:
            existing_state = conversation_state_from_row(
                conversation_state_row(con, cid, user_id=scoped_user, soul_id=scoped_soul)
            )

        if existing_state is None:
            if scoped_soul is None:
                raise HTTPException(status_code=400, detail="soul_id is required")
            seed = conversation_state_empty(cid, scoped_soul, scoped_user)
            seed["updated_at"] = datetime.now(UTC).isoformat()
            con.execute(
                """
INSERT OR IGNORE INTO conversations (
    conversation_id, soul_id, user_id, memorize_chat,
    digest_cursor, rolling_summary, rolling_summary_cursor_id, rolling_summary_updated_at,
    prior_context, pending_segment_ids,
    last_memorize_at,
    updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""",
                (
                    seed["conversation_id"],
                    seed.get("soul_id"),
                    seed.get("user_id"),
                    1 if seed.get("memorize_chat", True) else 0,
                    int(seed.get("digest_cursor") or 0),
                    seed.get("rolling_summary"),
                    seed.get("rolling_summary_cursor_id"),
                    seed.get("rolling_summary_updated_at"),
                    seed.get("prior_context"),
                    json_to_db(seed.get("pending_segment_ids") or []),
                    seed.get("last_memorize_at"),
                    seed.get("updated_at"),
                ),
            )
            if owns_connection and not (patch_import or patch_failure):
                con.commit()
            existing_state = conversation_state_from_row(
                conversation_state_row(con, cid, user_id=scoped_user, soul_id=scoped_soul)
            ) or seed

        soul_updates = {k: raw_updates.pop(k) for k in list(raw_updates) if k in _soul_state._VALID_FIELDS}
        finish_work = raw_updates.pop("finish_segment_work", False)
        if patch_failure:
            soul_updates["memorize_failure"] = patch_memorize_failure(
                con, soul_updates.get("memorize_failure", _MISSING),
                segment_work=raw_updates.pop("memorize_segment_work", None), finish=finish_work,
                resolve_source_checkpoint=resolve_source_checkpoint,
                expected_failure=raw_updates.pop("_expected_memorize_failure", _MISSING),
            )
        for append_key, field in (
            ("append_retrieval_ids_since_consolidation", "retrieval_ids_since_consolidation"),
            ("append_prior_context_ids_since_consolidation", "prior_context_ids_since_consolidation"),
        ):
            appended = raw_updates.pop(append_key, None)
            if appended is not None:
                current = _soul_state.read(con)
                soul_updates[field] = merge_unique_text_lists(current.get(field), appended)
        for remove_key, field in (
            ("remove_retrieval_ids_since_consolidation", "retrieval_ids_since_consolidation"),
            ("remove_prior_context_ids_since_consolidation", "prior_context_ids_since_consolidation"),
        ):
            removed = set(normalize_text_list(raw_updates.pop(remove_key, None)))
            if removed:
                current = _soul_state.read(con)
                soul_updates[field] = [
                    item for item in normalize_text_list(current.get(field)) if item not in removed
                ]
        if soul_updates:
            _soul_state.write(con, soul_updates)
        append_pending_segment_ids = raw_updates.pop("append_pending_segment_ids", None)
        field_updates: dict[str, Any] = {}
        if patch_import:
            record = existing_state.get("import_state")
            if record is None:
                raise HTTPException(status_code=400, detail="Historical writes require registered import state")
            advancing = "import_memorize_cursor" in raw_updates
            cursor = max(record["memorize_cursor"], raw_updates.pop("import_memorize_cursor", record["memorize_cursor"]))
            pending = merge_unique_text_lists(record["pending_segment_ids"], raw_updates.pop("append_import_pending_segment_ids", []))
            field_updates["import_state"] = {**record, "memorize_cursor": cursor, "pending_segment_ids": pending,
                "error": raw_updates.pop("import_error", record.get("error")),
                "stage": (("consolidation" if pending else "complete" if cursor == record["history_end_index"] - 1 else "memorize")
                          if advancing else raw_updates.pop("import_stage", record["stage"]))}
            if "import_ordinary_waiting" in raw_updates:
                field_updates["import_state"]["ordinary_waiting"] = raw_updates.pop("import_ordinary_waiting")
            work = {**record.get("segment_work", {}), **raw_updates.pop("import_segment_work", {})}
            if finish_work:
                if any(phase != "review" for phase in work.values()):
                    raise RuntimeError("Import dedupe is still unfinished")
                work.clear()
            if work:
                field_updates["import_state"]["segment_work"] = work
            else:
                field_updates["import_state"].pop("segment_work", None)

        for cursor, source_id, source_ts in (
            ("digest_cursor", "digest_cursor_source_message_id", "digest_cursor_ts"),
            (
                "rolling_summary_cursor_id",
                "rolling_summary_cursor_source_message_id",
                "rolling_summary_cursor_ts",
            ),
        ):
            has_cursor = cursor in raw_updates
            has_source_id = source_id in raw_updates
            has_source_ts = source_ts in raw_updates
            if (has_source_id or has_source_ts) and not has_cursor:
                raise HTTPException(status_code=400, detail=f"{cursor} is required with its checkpoint")
            if not has_cursor:
                continue
            if has_source_id != has_source_ts:
                raise HTTPException(status_code=400, detail=f"{cursor} checkpoint must be complete")
            if has_source_id and (
                (raw_updates[source_id] is None) != (raw_updates[source_ts] is None)
            ):
                raise HTTPException(status_code=400, detail=f"{cursor} checkpoint must be complete")
        for key, value in raw_updates.items():
            if key in {
                "memorize_chat",
                "digest_cursor",
                "digest_cursor_source_message_id",
                "digest_cursor_ts",
                "rolling_summary",
                "rolling_summary_cursor_id",
                "rolling_summary_cursor_source_message_id",
                "rolling_summary_cursor_ts",
                "rolling_summary_updated_at",
                "prior_context",
                "pending_segment_ids",
                "import_state",
                "last_memorize_at",
                "last_display_segment_start_index",
                "last_display_segment_end_index",
                "last_display_segment_at",
                "undo_snapshot",
                "last_background_error",
                "last_background_error_at",
                "atomic_session_started_at",
                "atomic_session_ended_at",
                "atomic_send_conversation",
                "atomic_native_session_id",
                "atomic_native_workspace",
                "atomic_native_turn",
            }:
                field_updates[key] = value

        for cursor, source_id, source_ts in (
            ("digest_cursor", "digest_cursor_source_message_id", "digest_cursor_ts"),
            (
                "rolling_summary_cursor_id",
                "rolling_summary_cursor_source_message_id",
                "rolling_summary_cursor_ts",
            ),
        ):
            if cursor not in field_updates or source_id not in field_updates:
                continue
            if field_updates[source_id] is None:
                continue
            source_message_id = str(field_updates[source_id] or "").strip()
            if not source_message_id or field_updates[source_ts] is None:
                raise HTTPException(status_code=400, detail=f"{cursor} checkpoint must be complete")
            try:
                timestamp = int(field_updates[source_ts])
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=400, detail=f"{source_ts} must be an integer") from exc
            field_updates[source_id] = source_message_id
            field_updates[source_ts] = timestamp

        if append_pending_segment_ids is not None:
            base_pending = field_updates.get(
                "pending_segment_ids", existing_state.get("pending_segment_ids")
            )
            field_updates["pending_segment_ids"] = merge_unique_text_lists(
                base_pending,
                append_pending_segment_ids,
            )
        remove_pending_segment_ids = raw_updates.pop("remove_pending_segment_ids", None)
        if remove_pending_segment_ids is not None:
            base_pending = field_updates.get(
                "pending_segment_ids", existing_state.get("pending_segment_ids")
            )
            removed = set(normalize_text_list(remove_pending_segment_ids))
            field_updates["pending_segment_ids"] = [
                segment_id
                for segment_id in normalize_text_list(base_pending)
                if segment_id not in removed
            ]

        if "digest_cursor" in field_updates:
            try:
                field_updates["digest_cursor"] = max(-1, int(field_updates.get("digest_cursor") or 0))
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=400, detail="digest_cursor must be an integer") from exc
        if "rolling_summary_cursor_id" in field_updates:
            raw_cursor_id = field_updates.get("rolling_summary_cursor_id")
            if raw_cursor_id is None:
                field_updates["rolling_summary_cursor_id"] = None
            else:
                try:
                    field_updates["rolling_summary_cursor_id"] = max(-1, int(raw_cursor_id))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise HTTPException(status_code=400, detail="rolling_summary_cursor_id must be an integer") from exc
        if "rolling_summary" in field_updates:
            raw_summary = field_updates.get("rolling_summary")
            field_updates["rolling_summary"] = None if raw_summary is None else (str(raw_summary).strip() or None)
        if "rolling_summary_updated_at" in field_updates:
            raw_rs_at = field_updates.get("rolling_summary_updated_at")
            field_updates["rolling_summary_updated_at"] = None if raw_rs_at is None else (str(raw_rs_at).strip() or None)
        if "memorize_chat" in field_updates:
            field_updates["memorize_chat"] = 1 if bool(field_updates.get("memorize_chat")) else 0
        if "last_memorize_at" in field_updates:
            raw_last = field_updates.get("last_memorize_at")
            field_updates["last_memorize_at"] = None if raw_last is None else (str(raw_last).strip() or None)
        for key in ("last_display_segment_start_index", "last_display_segment_end_index"):
            if key not in field_updates:
                continue
            raw_index = field_updates.get(key)
            if raw_index is None:
                field_updates[key] = None
                continue
            try:
                field_updates[key] = max(0, int(raw_index))
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=400, detail=f"{key} must be an integer") from exc
        if "last_display_segment_at" in field_updates:
            raw_display_at = field_updates.get("last_display_segment_at")
            field_updates["last_display_segment_at"] = None if raw_display_at is None else (str(raw_display_at).strip() or None)
        if "pending_segment_ids" in field_updates:
            field_updates["pending_segment_ids"] = normalize_text_list(field_updates["pending_segment_ids"])
        if "import_state" in field_updates:
            try:
                field_updates["import_state"] = normalize_import_state(field_updates["import_state"])
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if field_updates:
            field_updates["updated_at"] = datetime.now(UTC).isoformat()
            assignments: list[str] = []
            params: list[Any] = []
            for key, value in field_updates.items():
                assignments.append(f"{key} = ?")
                if key in {"pending_segment_ids", "undo_snapshot", "import_state", "prior_context", "atomic_native_turn"}:
                    params.append(json_to_db(value))
                elif key == "memorize_chat":
                    params.append(1 if bool(value) else 0)
                elif key == "digest_cursor":
                    params.append(int(value or 0))
                elif key in {"last_display_segment_start_index", "last_display_segment_end_index"}:
                    params.append(None if value is None else int(value or 0))
                else:
                    params.append(value)
            params.append(cid)
            con.execute(
                f"UPDATE conversations SET {', '.join(assignments)} WHERE conversation_id = ?",
                tuple(params),
            )
        if owns_connection and (soul_updates or field_updates):
            con.commit()

        state_out = conversation_state_from_row(
            conversation_state_row(con, cid, user_id=scoped_user, soul_id=scoped_soul)
        )
        if state_out is None:
            state_out = conversation_state_empty(cid, scoped_soul, scoped_user)
        state_out.update(_soul_state.read(con))
        return state_out, db_path
    finally:
        if owns_connection:
            con.close()
