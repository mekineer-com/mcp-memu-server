import asyncio
import json
import logging
import os
import re
import signal
import sys
import sqlite3
import threading
import time
import uuid
import warnings
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from memu.app import MemoryService
from memu.app.memorize import estimate_memorize_context_load
from memu.app.settings import MemorizeConfig
from memu.database.models import MemoryCategory
from memu.app.graph import (
    ChatMemorySourceRole,
    ChatMemoryType,
    MemoryCitationConflictError,
)
from pydantic import BaseModel, ConfigDict, Field

from app import procedural as _procedural
from app.config import (
    STARTUP_WARNINGS as _STARTUP_WARNINGS,
    STORAGE_STATUS as _STORAGE_STATUS,
    SoulIdError as _SoulIdError,
    blob_config_from_cfg as _blob_config_from_cfg,
    config_path as _config_path,
    database_config_from_cfg as _database_config_from_cfg,
    default_llm_profiles_from_server_config as _default_llm_profiles_from_server_config,
    ensure_storage_paths as _ensure_storage_paths,
    get_storage_dir as _get_storage_dir,
    is_ephemeral_db as _is_ephemeral_db,
    load_config as _load_config,
    load_soul_gen_config as _load_soul_gen_config,
    mask_config as _mask_config,
    merge_model_config as _merge_model_config,
    normalize_sqlite_dsn as _normalize_sqlite_dsn,
    procedural_db_path as _procedural_db_path,
    procedural_yaml_dir as _procedural_yaml_dir,
    save_config as _save_config,
    sqlite_dir_from_cfg as _sqlite_dir_from_cfg,
    sqlite_dsn_for_scope as _sqlite_dsn_for_scope,
    sqlite_file_from_dsn as _sqlite_file_from_dsn,
)
from app.db import (
    json_from_db as _json_from_db,
    json_to_db as _json_to_db,
    normalize_text_list as _normalize_text_list,
    sqlite_connect as _sqlite_connect,
    sqlite_ensure_conversation_state_schema as _sqlite_ensure_conversation_state_schema,
    sqlite_ensure_nonempty as _sqlite_ensure_nonempty,
    sqlite_pragmas as _sqlite_pragmas,
    sqlite_table_columns as _sqlite_table_columns,
)
from app.services import admin_routes as _admin_routes
from app.services import activity_messages as _activity_messages
from app.services import apimw as _apimw
from app.services import cross_history as _cross_history
from app.services import free_turn as _free_turn
from app.services import entity_routes as _entity_routes
from app.services import graph_routes as _graph_routes
from app.services import mentra_routes as _mentra_routes
from app.services import owner as _owner
from app.services import review_routes as _review_routes
from app.services import souls as _souls
from app.services import whatsapp_outbounds as _whatsapp_outbounds
from app.services.consolidation import (
    ConsolidationDeps,
    _run_consolidation_pipeline_once as _consolidation_pipeline_once,
)
from app.services.intention_state import (
    append_memory_cache_entry as _append_memory_cache_entry,
    validate_intentions as _validate_intentions,
    normalize_memory_cache as _normalize_memory_cache_impl,
    remove_intentions as _remove_intentions,
    restore_memory_cache_after_undo as _restore_memory_cache_after_undo,
    restore_intentions as _restore_intentions,
)
from app.services import crud_endpoints as _crud_endpoints
from app.services import conversation_sources as _conversation_sources
from app.services import mcp_tools as _mcp_tools
from app.services import message_log as _message_log
from app.services import retrieve_orchestration as _retrieve_orchestration
from app.services import soul_state as _soul_state
from app.services.conversation_id import canonical_conversation_id as _canonical_conversation_id
from app.services.narrative_self import snapshot_previous_narrative_self
from app.services import memorize_endpoint as _memorize_endpoint
from app.services import service_factory as _service_factory
from app.services import import_routes as _import_routes
from app.services import atomic_chat as _atomic_chat
from app.services.payload import (
    message_ts_ms as _message_ts_ms,
    _canonicalize_scope_where,
    _extract_conversation_id,
    _extract_result_item_ids,
    _extract_scope,
    _item_sig,
    _label_owner_messages,
    _normalize_conversation,
    _normalize_turn_history,
    _parse_as_of_datetime,
    parse_iso_datetime,
    _parse_turn_ts_ms,
    _payload_signature,
    _pick_str,
    _safe_payload,
)
from app.services import sqlite_scope as _sqlite_scope
from app.services.state import (
    conversation_state_empty as _conversation_state_empty,
    conversation_state_from_row as _conversation_state_from_row_impl,
    conversation_state_row as _conversation_state_row,
    effective_digest_cursor_from_row as _effective_digest_cursor_from_row,
    patch_memorize_failure as _patch_memorize_failure,
    write_conversation_state as _write_conversation_state_impl,
)
from app.services.turn_contract import (
    build_conversations_block as _build_conversations_block,
    build_turn_context_block as _build_turn_context_block,
    build_turn_prompt as _build_turn_prompt,
    format_memory_line as _format_memory_line,
    format_memory_legend as _format_memory_legend,
    format_shaped_by_line as _format_shaped_by_line,
    format_time_anchor as _format_time_anchor,
    make_turn_identity_prompt as _make_turn_identity_prompt,
    make_turn_system_prompt as _make_turn_system_prompt,
    parse_turn_contract as _parse_turn_contract,
    render_anchor_context as _render_anchor_context,
)


# ==== Module state & constants ====

logger = logging.getLogger(__name__)
_apimw._main = sys.modules[__name__]
_cross_history._main = sys.modules[__name__]
_message_log._main = sys.modules[__name__]
_PROMPT_LOGGER = logging.getLogger("uvicorn.error")
_MENTRA_RECALL_ACTIVE: ContextVar[bool] = ContextVar("mentra_recall_active", default=False)
_TURN_PRESERVE_UNDO: ContextVar[bool] = ContextVar("turn_preserve_undo", default=False)
_TURN_REPLY_PUBLISHER: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar("turn_reply_publisher", default=None)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    global _FREE_TURN_FOLLOW_UP_TASK
    if _FREE_TURN_FOLLOW_UP_TASK is None or _FREE_TURN_FOLLOW_UP_TASK.done():
        for db_path in _free_turn_followup_db_paths():
            _free_turn._reset_interrupted_free_turn_followups(
                db_path, sqlite_connect=_sqlite_connect, sqlite_has_rows_quietly=_sqlite_has_rows_quietly)
        _FREE_TURN_FOLLOW_UP_TASK = asyncio.create_task(_free_turn_followup_scheduler())
    try:
        yield
    finally:
        task = _FREE_TURN_FOLLOW_UP_TASK
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        _FREE_TURN_FOLLOW_UP_TASK = None


app = FastAPI(title="mcp-memu-server", version="0.4.0", lifespan=_app_lifespan)


@app.exception_handler(_owner.OwnerIdentityError)
async def _owner_identity_error(_request: Request, exc: _owner.OwnerIdentityError):
    status = 503 if isinstance(exc, _owner.OwnerStorageError) else 409
    return JSONResponse(status_code=status, content={"detail": str(exc)})


class AtomicSessionStartRequest(BaseModel):
    user_id: str
    soul_id: str
    conversation_id: str | None = None
    message: str | None = None
    soul_card: str | None = None
    debug: bool = False


class AtomicSessionEndRequest(BaseModel):
    user_id: str
    soul_id: str
    conversation_id: str
    activity_recap: str | None = None
    transcript: list[dict[str, Any]] = Field(default_factory=list)


class AtomicManualMemoryRequest(BaseModel):
    user_id: str
    soul_id: str
    text: str


class AtomicChatMemoryRequest(AtomicManualMemoryRequest):
    model_config = ConfigDict(extra="forbid")

    memory_type: ChatMemoryType
    source_role: ChatMemorySourceRole | None = None
    day: str | None = Field(default=None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class AtomicPromptLogRequest(BaseModel):
    conversation_id: str | None = None
    model: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)


_BUILD_ID: str = "fix48.debloat.bloatRemoval.concepts"
_SLEEP_SPLIT_MIN_LULL_SECONDS: int = 3 * 60 * 60
_DEFAULT_MIN_CHUNK_TOKENS: int = 8000
_DEFAULT_BACKGROUND_SUMMARY_TOKENS: int = 1000
_MIN_CHUNK_TOKENS: int = _DEFAULT_MIN_CHUNK_TOKENS
_BACKGROUND_SUMMARY_TOKENS: int = _DEFAULT_BACKGROUND_SUMMARY_TOKENS
# Uniform runaway-protection caps for LLM calls. Not business logic —
_BACKGROUND_TASKS: set[asyncio.Task] = set()  # prevent GC of fire-and-forget tasks
_CONSOLIDATION_RUNNING: dict[tuple[str, str], bool] = {}  # True marks historical work, not ordinary recovery.
_LOG_PROMPTS: bool = False


# ==== Token estimation & segment planning ====

_estimate_tokens = _memorize_endpoint.estimate_tokens
_estimate_unmemorized_tokens = _memorize_endpoint.estimate_unmemorized_tokens


# ==== Memorize background orchestration ====

async def _run_forced_memorize_from_turn(payload: dict[str, Any]) -> bool:
    success = await _memorize_endpoint.run_forced_memorize_from_turn(
        payload,
        memorize_handler=_memorize_admitted,
        logger=logger,
        get_memorize_lock=_get_memorize_lock,
        memorize_lock_key=_memorize_lock_key,
        write_conversation_state=_write_conversation_state,
    )
    scope = _extract_scope(payload) or {}
    uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not success and not _paid_work_state(uid, sid).get("memorize_failure") and not _defer_memorize_for_import(
        _extract_conversation_id(payload), uid, sid,
    ):
        cid = _extract_conversation_id(payload)
        state, _, _ = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=sid)
        _write_conversation_state(cid, user_id=uid, soul_id=sid, updates={"memorize_failure": {
            "conversation_id": cid, "paused": True,
            "error": state.get("last_background_error") or "Memorize failed. Retry in launcher.",
            "targets": payload.get("_final_cursors") or {},
            "filing_policy": _memorize_endpoint.captured_filing_policy(
                payload.get("_final_cursors") or {}, payload.get("_background_rolling_summaries") or {},
            ),
        }})
    return success


def _has_category_content(c: dict[str, Any]) -> bool:
    summary = str(c.get("summary") or "").strip()
    desc = str(c.get("description") or "").strip()
    return bool(summary or desc)


def _background_sleep_gap_detected(
    *,
    history: list[dict[str, Any]],
    safe: dict[str, Any],
    min_chunk_tokens: int,
) -> bool:
    return _memorize_endpoint.unmemorized_sleep_gap_detected(
        history,
        digest_cursor=-1,
        logger=logger,
        min_chunk_tokens=min_chunk_tokens,
        sleep_split_min_lull_seconds=_SLEEP_SPLIT_MIN_LULL_SECONDS,
    )


def _load_background_rollup_tail(
    *,
    conversation_id: str,
    user_id: str,
    soul_id: str,
    rolling_summary_cursor_id: int | None,
    min_timestamp: int | None = None,
    import_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    storage_dir, hermes_home_path, sessions_index_path, state_db_path = _resolve_cross_source_paths()
    source_label = _message_log.derive_source_label(conversation_id)
    if source_label.startswith("whatsapp:"):
        active_since = _load_soul_active_since(
            soul_id,
            hermes_home_path=hermes_home_path,
            state_db_path=state_db_path,
        )
        web_source_db_path = _resolve_whatsapp_web_source_config()
        assistant_speakers = _conversation_sources.load_whatsapp_assistant_source_speakers(
            conversation_id=conversation_id,
            hermes_home=hermes_home_path,
            sessions_index_path=sessions_index_path,
            state_db_path=state_db_path,
        )
        tail = _conversation_sources.load_whatsapp_web_source_tail_after_rowid(
            conversation_id=conversation_id,
            after_rowid=rolling_summary_cursor_id,
            soul_id=soul_id,
            hermes_home=hermes_home_path,
            web_source_db_path=web_source_db_path,
            min_timestamp=max(
                (value for value in (active_since, min_timestamp) if value is not None),
                default=None,
            ),
            assistant_source_speakers=assistant_speakers,
        )
        _stamp_assistant_display_name(tail, soul_id)
        return tail
    tail = _load_tail_for_source_conversation(
        conversation_id=conversation_id, user_id=user_id, soul_id=soul_id,
        since_cursor=int(rolling_summary_cursor_id) if rolling_summary_cursor_id is not None else -1,
        recent_fallback_messages=0, storage_dir=storage_dir, hermes_home_path=hermes_home_path,
        sessions_index_path=sessions_index_path, state_db_path=state_db_path,
        min_timestamp=min_timestamp, import_state=import_state,
    )
    _stamp_assistant_display_name(tail, soul_id)
    return tail


async def _run_background_rollup_for_conversation(
    *,
    conversation_id: str,
    user_id: str,
    soul_id: str,
    safe_payload: dict[str, Any],
    service: MemoryService | None = None,
) -> str:
    cid = str(conversation_id or "").strip()
    uid = str(user_id or "").strip()
    sid = str(soul_id or "").strip()
    if not cid or not uid or not sid:
        return "skipped_scope"
    if _soul_activity_pause(uid, sid):
        return "skipped_paused"

    state_lock = _get_memorize_lock(_memorize_lock_key(uid, sid))
    async with state_lock:
        if _memorize_lock_key(uid, sid) in _FORCED_MEMORIZE_INFLIGHT:
            return "skipped_memorize_running"
        db_path = _sqlite_current_path(uid, sid)
        if db_path is None or not db_path.exists():
            return "skipped_no_db"
        identity = _souls.soul_db_identity(db_path)
        con = _sqlite_connect(db_path, mode="rw")
        try:
            con.row_factory = sqlite3.Row
            _sqlite_ensure_conversation_state_schema(con)
            state_row = _conversation_state_from_row(_conversation_state_row(con, cid, user_id=uid, soul_id=sid))
        finally:
            con.close()
        if state_row is None:
            return "skipped_missing_state"
        if _cross_history._source_memorize_policy(cid, state_row) is not False:
            return "skipped_primary_chat"

        def apply_updates(updates: dict[str, Any]) -> bool:
            if _sillytavern_source_deleted(cid, uid, sid):
                return False
            if not db_path.exists():
                return False
            if _sqlite_current_path(uid, sid) != db_path:
                return False
            if identity != _souls.soul_db_identity(db_path):
                return False
            if _soul_activity_pause(uid, sid) or _memorize_lock_key(uid, sid) in _FORCED_MEMORIZE_INFLIGHT:
                return False
            con = _sqlite_connect(db_path, mode="rw")
            try:
                con.row_factory = sqlite3.Row
                con.execute("BEGIN IMMEDIATE")
                current = _conversation_state_from_row(_conversation_state_row(con, cid, user_id=uid, soul_id=sid))
                if current is None or _cross_history._source_memorize_policy(cid, current) is not False:
                    return False
                fields = ("rolling_summary", "rolling_summary_cursor_id", "rolling_summary_cursor_source_message_id",
                          "rolling_summary_cursor_ts", "rolling_summary_updated_at", "last_memorize_at",
                          "digest_cursor", "digest_cursor_source_message_id", "digest_cursor_ts")
                if any(current.get(field) != state_row.get(field) for field in fields):
                    return False
                if (current.get("import_state") or {}).get("history_end_index") != (state_row.get("import_state") or {}).get("history_end_index"):
                    return False
                if any(current.get(field) != state_row.get(field) for field in ("last_background_error", "last_background_error_at")):
                    updates.pop("last_background_error", None)
                    updates.pop("last_background_error_at", None)
                _write_conversation_state(cid, user_id=uid, soul_id=sid, updates=updates, connection=con)
                con.commit()
                return True
            finally:
                con.close()

        def record_failure(exc: Exception) -> None:
            apply_updates({
                "last_background_error": f"background_rollup_failed: {type(exc).__name__}: {str(exc)[:220]}"[:300],
                "last_background_error_at": datetime.now(UTC).isoformat(),
            })

        try:
            rolling_cursor_id, min_timestamp, web_source = _cross_history._resolve_background_cursor(cid, state_row)
            tail = _load_background_rollup_tail(
                conversation_id=cid,
                user_id=uid,
                soul_id=sid,
                rolling_summary_cursor_id=rolling_cursor_id,
                min_timestamp=min_timestamp,
                import_state=state_row.get("import_state"),
            )
            if len(tail) < 2:
                return "skipped_short_tail"

            tail_end_cursor = int(tail[-1].get("source_conversation_index") or 0)
            if tail_end_cursor <= 0:
                return "skipped_short_tail"

            sleep_history: list[dict[str, Any]] = []
            tokenize_messages: list[dict[str, Any]] = []
            for msg in tail:
                content = str(msg.get("content") or "").strip()
                if not content:
                    continue
                ts_ms = _parse_turn_ts_ms(msg.get("received_at"))
                if ts_ms is None:
                    continue
                sleep_history.append({"content": content, "ts_ms": ts_ms})
                tokenize_messages.append({"content": content})
            if len(sleep_history) < 2:
                return "skipped_short_tail"

            token_estimate = _estimate_tokens(tokenize_messages)
            if token_estimate < int(_BACKGROUND_SUMMARY_TOKENS):
                return "skipped_tokens"
            if not _background_sleep_gap_detected(
                history=sleep_history,
                safe=safe_payload,
                min_chunk_tokens=int(_BACKGROUND_SUMMARY_TOKENS),
            ):
                return "skipped_lull"

            prior_summary = str(state_row.get("rolling_summary") or "").strip() or None
            llm_service = service or _get_service_from_payload(
                {
                    **safe_payload,
                    "user": {"user_id": uid, "soul_id": sid, "conversation_id": cid},
                    "conversation_id": cid,
                },
                operation="rollup",
            )
            tail = _label_owner_messages(
                tail, user_id=uid, user_name=llm_service.user_config.user_name, conversation_id=cid,
            )
            summary_input = [
                {
                    "role": str(msg.get("role") or "unknown"),
                    "name": str(msg.get("speaker") or "").strip() or None,
                    "content": str(msg.get("content") or ""),
                    "source_label": msg.get("source_label"),
                    "_message_index": int(msg.get("source_conversation_index") or 0),
                }
                for msg in tail
            ]
        except Exception as exc:
            record_failure(exc)
            raise

    try:
        new_summary = str(
            await llm_service.summarize_background_chat_rollup(
                prior_summary=prior_summary,
                messages=summary_input,
                soul_name=sid,
            )
            or ""
        ).strip()
        if not new_summary:
            raise RuntimeError("background summarize returned empty summary")
        now_iso = datetime.now(UTC).isoformat()
        updates = {
            "rolling_summary": new_summary,
            "rolling_summary_cursor_id": tail_end_cursor,
            "rolling_summary_updated_at": now_iso,
            "updated_at": now_iso,
            "last_background_error": None,
            "last_background_error_at": None,
        }
        if web_source:
            checkpoint = _source_cursor_checkpoint(tail, web_source=True)
            if checkpoint is None:
                raise RuntimeError("WhatsApp web_source rollup has no checkpoint")
            updates.update(
                rolling_summary_cursor_id=checkpoint["cursor"],
                rolling_summary_cursor_source_message_id=checkpoint["source_message_id"],
                rolling_summary_cursor_ts=checkpoint["ts"],
            )
    except Exception as exc:
        async with state_lock:
            record_failure(exc)
        raise
    async with state_lock:
        return "rolled_up" if apply_updates(updates) else "skipped_state_changed"


def _queue_background_rollup_task(
    *,
    conversation_id: str,
    user_id: str,
    soul_id: str,
    safe_payload: dict[str, Any],
    service: MemoryService | None = None,
) -> None:
    marker = f"{user_id}::{soul_id}::{conversation_id}"
    if not _mark_inflight(_BACKGROUND_ROLLUP_INFLIGHT, marker):
        return
    task = asyncio.create_task(
        _run_background_rollup_for_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            soul_id=soul_id,
            safe_payload=safe_payload,
            service=service,
        )
    )
    _BACKGROUND_TASKS.add(task)

    def _on_done(done_task: asyncio.Task) -> None:
        try:
            done_task.result()
        except Exception:
            logger.exception("background rollup task failed for %s", marker)
        finally:
            _BACKGROUND_TASKS.discard(done_task)
            _clear_inflight(_BACKGROUND_ROLLUP_INFLIGHT, marker)

    task.add_done_callback(_on_done)


def _attachment_workspace() -> str | None:
    return _free_turn._attachment_workspace(_CONFIG)


def _parse_free_turn_contract(raw: Any) -> dict[str, Any]:
    return _free_turn._parse_free_turn_contract(
        raw,
        config=_CONFIG,
        parse_turn_contract=_parse_turn_contract,
        logger=logger,
    )


def _turn_generation_metadata(service: Any) -> dict[str, str]:
    return _free_turn._turn_generation_metadata(service)


async def _run_free_turn_chain(
    *,
    marker: str,
    service: MemoryService,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    session_id: str | None,
    initial_reason: str,
    initial_contract: dict[str, Any],
    safe_payload: dict[str, Any],
    soul_card: str | None,
    initial_context: str = "",
) -> None:
    await _free_turn._run_free_turn_chain(
        marker=marker,
        service=service,
        user_id=user_id,
        soul_id=soul_id,
        conversation_id=conversation_id,
        session_id=session_id,
        initial_reason=initial_reason,
        initial_contract=initial_contract,
        safe_payload=safe_payload,
        soul_card=soul_card,
        initial_context=initial_context,
        config=_CONFIG,
        make_turn_system_prompt=_make_turn_system_prompt,
        parse_free_turn_contract=_parse_free_turn_contract,
        record_activity_message=_record_activity_message,
        activity_recap_from_contract=_activity_recap_from_contract,
        apply_annulments=_apply_free_turn_annulments,
        insert_whatsapp_outbound=_insert_whatsapp_outbound,
        schedule_free_turn_follow_up=_schedule_free_turn_follow_up,
        clear_inflight=_clear_inflight,
        free_turn_inflight=_FREE_TURN_INFLIGHT,
        require_soul_active=_require_soul_active,
        logger=logger,
    )


def _queue_free_turn_chain(
    *,
    service: MemoryService,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    session_id: str | None,
    initial_reason: str,
    initial_contract: dict[str, Any],
    safe_payload: dict[str, Any],
    soul_card: str | None,
    initial_context: str = "",
) -> bool:
    return _free_turn._queue_free_turn_chain(
        service=service,
        user_id=user_id,
        soul_id=soul_id,
        conversation_id=conversation_id,
        session_id=session_id,
        initial_reason=initial_reason,
        initial_contract=initial_contract,
        safe_payload=safe_payload,
        soul_card=soul_card,
        initial_context=initial_context,
        mark_inflight=_mark_inflight,
        free_turn_inflight=_FREE_TURN_INFLIGHT,
        background_tasks=_BACKGROUND_TASKS,
        run_free_turn_chain=_run_free_turn_chain,
        logger=logger,
    )


# ==== Server state (locks, inflight, shutdown) ====

_SERVER_INSTANCE_ID: str = str(uuid.uuid4())
_SERVER_STARTED_AT_UNIX: float = time.time()
_LAST_CALLS: deque[dict[str, Any]] = deque(maxlen=50)
_LAST_HTTP: deque[dict[str, Any]] = deque(maxlen=200)
_MEMORIZE_LOCKS: dict[str, asyncio.Lock] = {}
_MEMORIZE_PROGRESS: dict[str, dict[str, Any]] = {}
_MEMORIZE_CANCEL: set[str] = set()


def _get_memorize_lock(key: str) -> asyncio.Lock:
    lock = _MEMORIZE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _MEMORIZE_LOCKS[key] = lock
    return lock


_STATE_LOCK = threading.Lock()
_ACTIVE_HTTP_REQUESTS: int = 0
_ACTIVE_WORK_REQUESTS: int = 0
_SHUTDOWN_TASK: asyncio.Task | None = None
_APIMW_INFLIGHT: set[str] = set()
_BACKGROUND_ROLLUP_INFLIGHT: set[str] = set()
_FORCED_MEMORIZE_INFLIGHT: dict[str, bool | None] = {}  # True: import; False: Memorize; None: edit/photo.
_FORCED_MEMORIZE_RECHECK: dict[str, dict[str, Any]] = {}
_FREE_TURN_INFLIGHT: set[str] = set()
_FREE_TURN_FOLLOW_UP_INFLIGHT: set[str] = set()
_FREE_TURN_FOLLOW_UP_TASK: asyncio.Task | None = None
_SHUTDOWN_STATE: dict[str, Any] = {
    "draining": False,
    "stopping": False,
    "requestedAtUnix": None,
    "requestedBy": None,
    "reason": None,
    "maxWaitSec": 0,
    "timedOut": False,
}



def _mark_apimw_inflight(*args: Any, **kwargs: Any) -> Any:
    return _apimw._mark_apimw_inflight(*args, **kwargs)

def _clear_apimw_inflight(*args: Any, **kwargs: Any) -> Any:
    return _apimw._clear_apimw_inflight(*args, **kwargs)

def _parse_apimw_json_response(*args: Any, **kwargs: Any) -> Any:
    return _apimw._parse_apimw_json_response(*args, **kwargs)

async def _apimw_retrieve_items(*args: Any, **kwargs: Any) -> Any:
    return await _apimw._apimw_retrieve_items(*args, **kwargs)

async def _apimw_collect_memory_items(*args: Any, **kwargs: Any) -> Any:
    return await _apimw._apimw_collect_memory_items(*args, **kwargs)

async def _apimw_synthesize(*args: Any, **kwargs: Any) -> Any:
    return await _apimw._apimw_synthesize(*args, **kwargs)

async def _apimw_persist(*args: Any, **kwargs: Any) -> Any:
    return await _apimw._apimw_persist(*args, **kwargs)

async def _run_apimw(*args: Any, **kwargs: Any) -> Any:
    return await _apimw._run_apimw(*args, **kwargs)

def _apimw_cadence_due(*args: Any, **kwargs: Any) -> Any:
    return _apimw._apimw_cadence_due(*args, **kwargs)

def _turn_launch_apimw(*args: Any, **kwargs: Any) -> Any:
    return _apimw._turn_launch_apimw(*args, **kwargs)



def _mark_inflight(pool: set[str], marker: str) -> bool:
    key = str(marker or "").strip()
    if not key:
        return False
    with _STATE_LOCK:
        if key in pool:
            return False
        pool.add(key)
        return True


def _clear_inflight(pool: set[str], marker: str) -> None:
    key = str(marker or "").strip()
    if not key:
        return
    with _STATE_LOCK:
        pool.discard(key)


_CONTROL_PATHS: frozenset[str] = frozenset(
    ("/health", "/version", "/admin/shutdown", "/admin/shutdown/status", "/diag")
)


def _is_control_path(path: str) -> bool:
    p = str(path or "")
    if p in _CONTROL_PATHS or p.startswith("/diag/"):
        return True
    pref = str(_DIAG_PREFIX or "").rstrip("/")
    return bool(pref and (p == f"{pref}/diag" or p.startswith(f"{pref}/diag/")))


def _shutdown_snapshot() -> dict[str, Any]:
    with _STATE_LOCK:
        return {
            "draining": bool(_SHUTDOWN_STATE.get("draining")),
            "stopping": bool(_SHUTDOWN_STATE.get("stopping")),
            "requestedAtUnix": _SHUTDOWN_STATE.get("requestedAtUnix"),
            "requestedBy": _SHUTDOWN_STATE.get("requestedBy"),
            "reason": _SHUTDOWN_STATE.get("reason"),
            "maxWaitSec": int(_SHUTDOWN_STATE.get("maxWaitSec") or 0),
            "timedOut": bool(_SHUTDOWN_STATE.get("timedOut")),
            "activeHttpRequests": int(_ACTIVE_HTTP_REQUESTS),
            "activeWorkRequests": int(_ACTIVE_WORK_REQUESTS),
            "activeBackgroundTasks": _active_background_task_count(),
        }


def _active_background_task_count() -> int:
    return sum(1 for task in _BACKGROUND_TASKS if not task.done())


def _memorize_lock_key(user_id: str, soul_id: str) -> str:
    try:
        p = _sqlite_current_path(user_id, soul_id)
        if p is not None:
            return str(p)
    except OSError:
        logger.warning(
            "_memorize_lock_key: path lookup failed for soul_id=%r, using fallback key", soul_id, exc_info=True
        )
    return f"{user_id}::{soul_id}"


@asynccontextmanager
async def _retrieve_scope_lock(user_id: str, soul_id: str):
    if soul_id:
        async with _get_memorize_lock(_memorize_lock_key(user_id, soul_id)):
            yield
    else:
        yield


def _begin_shutdown_drain(requested_by: str | None, reason: str | None, max_wait_sec: int) -> bool:
    with _STATE_LOCK:
        already = bool(_SHUTDOWN_STATE.get("draining"))
        if already:
            return False
        _SHUTDOWN_STATE["draining"] = True
        _SHUTDOWN_STATE["stopping"] = False
        _SHUTDOWN_STATE["requestedAtUnix"] = time.time()
        _SHUTDOWN_STATE["requestedBy"] = str(requested_by or "").strip() or "local"
        _SHUTDOWN_STATE["reason"] = str(reason or "").strip() or "shutdown requested"
        _SHUTDOWN_STATE["maxWaitSec"] = max(0, int(max_wait_sec or 0))
        _SHUTDOWN_STATE["timedOut"] = False
        return True


async def _shutdown_when_idle(max_wait_sec: int) -> None:
    global _SHUTDOWN_TASK

    deadline = (time.time() + max_wait_sec) if max_wait_sec > 0 else None
    timed_out = False

    while True:
        with _STATE_LOCK:
            active_work = int(_ACTIVE_WORK_REQUESTS)
            active_followups = bool(_FREE_TURN_FOLLOW_UP_INFLIGHT)
        active_background = _active_background_task_count()
        if active_work <= 0 and active_background <= 0 and not active_followups:
            break
        if deadline is not None and time.time() >= deadline:
            timed_out = True
            break
        await asyncio.sleep(0.2)

    with _STATE_LOCK:
        _SHUTDOWN_STATE["stopping"] = True
        _SHUTDOWN_STATE["timedOut"] = timed_out

    await asyncio.sleep(0.05)
    signal.raise_signal(signal.SIGINT)

    _SHUTDOWN_TASK = None


def _schedule_shutdown(max_wait_sec: int) -> None:
    global _SHUTDOWN_TASK
    _SHUTDOWN_TASK = asyncio.create_task(_shutdown_when_idle(max_wait_sec))


# ==== HTTP middleware ====

@app.middleware("http")
async def _trace_requests(request: Request, call_next):
    global _ACTIVE_HTTP_REQUESTS, _ACTIVE_WORK_REQUESTS
    t0 = time.time()
    path = request.url.path
    is_control = _is_control_path(path)
    status = 500

    with _STATE_LOCK:
        draining = bool(_SHUTDOWN_STATE.get("draining"))
        _ACTIVE_HTTP_REQUESTS += 1
        if not is_control:
            _ACTIVE_WORK_REQUESTS += 1

    try:
        if request.method not in {"GET", "HEAD"} and not path.startswith("/integration/mentra/"):
            origin = request.headers.get("origin")
            site = request.headers.get("sec-fetch-site")
            if origin is not None or site is not None:
                listen = _CONFIG.get("listen") if isinstance(_CONFIG.get("listen"), dict) else {}
                host = listen.get("host")
                host = (host if isinstance(host, str) and host else "127.0.0.1").lower()
                trusted = host in {"0.0.0.0", "::"} or request.url.hostname in {host, "127.0.0.1", "localhost", "::1"}  # nosec B104 - compares the bind setting, does not bind a socket
                if (not trusted or origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
                        or site is not None and site not in {"same-origin", "none"}):
                    status = 403
                    return JSONResponse(status_code=status, content={"detail": "Cross-origin browser actions are not allowed"})
        if draining and not is_control:
            status = 503
            return JSONResponse(
                status_code=503,
                content={
                    "ok": False,
                    "error": "server_draining",
                    "message": "Server is draining and not accepting new work requests.",
                    "shutdown": _shutdown_snapshot(),
                },
            )

        edit_marker = None
        soul_write = re.fullmatch(r"/souls/([^/]+)/(?:relationships(?:/[^/]+)?|narrative_suggestion)", path)
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and (
            path.startswith(("/memory/", "/category/", "/soul-summary/",
                             "/integration/atomic/entities/", "/integration/atomic/memories/"))
            or path in {"/integration/atomic/entities", "/integration/atomic/memories"}
            or soul_write is not None
        ):
            scope = request.query_params
            if path in {"/integration/atomic/memories", "/integration/atomic/memories/from-chat"} or (
                soul_write and request.method != "DELETE"
            ):
                try:
                    body = await request.json()
                except ValueError:
                    body = None
                scope = body if isinstance(body, dict) else {}
            uid = str(scope.get("user_id") or "").strip()
            sid = str(soul_write.group(1) if soul_write else scope.get("soul_id") or "").strip()
            if uid and sid:
                try:
                    marker = _memorize_lock_key(uid, sid)
                except HTTPException as exc:
                    status = exc.status_code
                    return JSONResponse(status_code=status, content={"detail": exc.detail}, headers=exc.headers)
                except _owner.OwnerIdentityError as exc:
                    response = await _owner_identity_error(request, exc)
                    status = response.status_code
                    return response
                with _STATE_LOCK:
                    if marker in _FORCED_MEMORIZE_INFLIGHT or (uid, sid) in _CONSOLIDATION_RUNNING:
                        status = 409
                        return JSONResponse(status_code=status, content={
                            "detail": "Memory work is in progress; try again shortly.",
                        })
                    # Hold the existing claim, without masquerading as a running Memorize.
                    _FORCED_MEMORIZE_INFLIGHT[marker] = None
                    edit_marker = marker
        try:
            resp = await call_next(request)
        finally:
            if edit_marker is not None:
                await _finish_memorize_claim(edit_marker, True)
        status = getattr(resp, "status_code", 200)
        return resp
    finally:
        with _STATE_LOCK:
            _ACTIVE_HTTP_REQUESTS = max(0, _ACTIVE_HTTP_REQUESTS - 1)
            if not is_control:
                _ACTIVE_WORK_REQUESTS = max(0, _ACTIVE_WORK_REQUESTS - 1)

        dt_ms = int((time.time() - t0) * 1000)
        _LAST_HTTP.append(
            {
                "t": time.time(),
                "method": request.method,
                "path": path,
                "status": status,
                "ms": dt_ms,
            }
        )


# ==== Config loading & storage paths ====


class STUserModel(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


_CONFIG: dict[str, Any] = _load_config()

def _refresh_runtime_limits() -> None:
    global _MIN_CHUNK_TOKENS, _BACKGROUND_SUMMARY_TOKENS
    global _LOG_PROMPTS
    memorize_cfg = _CONFIG.get("memorize") if isinstance(_CONFIG.get("memorize"), dict) else {}
    try:
        _MIN_CHUNK_TOKENS = max(0, int(memorize_cfg.get("min_chunk_tokens", _DEFAULT_MIN_CHUNK_TOKENS)))
    except (TypeError, ValueError, OverflowError):
        _MIN_CHUNK_TOKENS = _DEFAULT_MIN_CHUNK_TOKENS
    try:
        _BACKGROUND_SUMMARY_TOKENS = max(
            0,
            int(memorize_cfg.get("background_summary_tokens", _DEFAULT_BACKGROUND_SUMMARY_TOKENS)),
        )
    except (TypeError, ValueError, OverflowError):
        _BACKGROUND_SUMMARY_TOKENS = _DEFAULT_BACKGROUND_SUMMARY_TOKENS
    debug_cfg = _CONFIG.get("debug") if isinstance(_CONFIG.get("debug"), dict) else {}
    _LOG_PROMPTS = bool(debug_cfg.get("log_prompts", False))


def _prompt_log_before(ctx: Any, request_view: Any) -> None:
    import time as _time
    ctx._llm_start = _time.monotonic()
    return None


def _format_prompt_payload_for_log(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return json.dumps(payload, ensure_ascii=False, indent=2).replace("\\n", "\n")

    rest = {key: value for key, value in payload.items() if key != "messages"}
    lines: list[str] = []
    if rest:
        lines.append(json.dumps(rest, ensure_ascii=False, indent=2).replace("\\n", "\n"))
    lines.append("messages:")
    for idx, message in enumerate(messages, 1):
        if not isinstance(message, Mapping):
            lines.extend(["", f"[{idx}]", str(message)])
            continue
        lines.extend(["", f"[{idx}] role: {message.get('role') or '-'}"])
        if message.get("name") is not None:
            lines.append(f"name: {message['name']}")
        if message.get("content") is not None:
            lines.extend(["content:", str(message["content"])])
        extras = {key: value for key, value in message.items() if key not in {"role", "name", "content"}}
        if extras:
            lines.extend(["metadata:", json.dumps(extras, ensure_ascii=False, indent=2).replace("\\n", "\n")])
    return "\n".join(lines)


def _log_mentra_prompt(instruction: str, model: str) -> None:
    if not _LOG_PROMPTS:
        return
    payload = _format_prompt_payload_for_log(
        {"messages": [{"role": "system", "content": instruction}]}
    )
    _PROMPT_LOGGER.info(
        "\n\n\n===== MENTRA START ===================================================\n\n"
        "[PROMPT] op=mentra.start model=%s\n%s",
        model,
        payload,
    )


def _prompt_log_after(ctx: Any, request_view: Any, response_view: Any, usage: Any) -> None:
    import time as _time
    elapsed = _time.monotonic() - getattr(ctx, "_llm_start", _time.monotonic())
    content = getattr(response_view, "content", None)
    kind = getattr(request_view, "kind", None)
    if kind == "embed":
        logger.info("[EMBED] elapsed=%.1fs", elapsed)
        return
    meta = getattr(request_view, "metadata", None) or {}
    payload = meta.get("payload")
    op = getattr(ctx, "operation", None) or "-"
    step = getattr(ctx, "step_id", None) or "-"
    req_id = str(getattr(ctx, "request_id", "") or "").strip() or "-"
    trace_id = str(getattr(ctx, "trace_id", "") or "").strip() or "-"
    model = getattr(ctx, "model", None) or "-"
    banner = f"===== {str(op).upper()} · {step} ".ljust(70, "=")
    lines = [
        "",
        "",
        "",
        banner,
        "",
        f"[PROMPT] trace={trace_id} req={req_id} op={op} step={step} model={model}",
    ]
    if isinstance(payload, dict):
        payload_log_text = _format_prompt_payload_for_log(payload)
        lines.append(f"[PAYLOAD] trace={trace_id} req={req_id} op={op} step={step} kind={kind or '-'} model={model}")
        lines.append(payload_log_text)
    finish_reason = getattr(usage, "finish_reason", None)
    in_tok = getattr(usage, "input_tokens", None)
    out_tok = getattr(usage, "output_tokens", None)
    total_tok = getattr(usage, "total_tokens", None)
    lines.append(
        (
            f"[RESPONSE] trace={trace_id} req={req_id} op={op} step={step} elapsed={elapsed:.1f}s "
            f"finish_reason={finish_reason} tokens=in:{in_tok}/out:{out_tok}/total:{total_tok} "
            f"content_chars={len(content or '')}"
        )
    )
    if content:
        lines.extend(["", content, ""])
    _PROMPT_LOGGER.info(
        "\n".join(lines),
    )


def _prompt_log_on_error(ctx: Any, request_view: Any, error: Any, usage: Any) -> None:
    import time as _time
    elapsed = _time.monotonic() - getattr(ctx, "_llm_start", _time.monotonic())
    if getattr(request_view, "kind", None) == "embed":
        logger.error("[EMBED] elapsed=%.1fs error=%s", elapsed, type(error).__name__)
        return
    meta = getattr(request_view, "metadata", None) or {}
    payload = meta.get("payload")
    op = getattr(ctx, "operation", None) or "-"
    step = getattr(ctx, "step_id", None) or "-"
    req_id = str(getattr(ctx, "request_id", "") or "").strip() or "-"
    trace_id = str(getattr(ctx, "trace_id", "") or "").strip() or "-"
    model = getattr(ctx, "model", None) or "-"
    banner = f"===== {str(op).upper()} · {step} ".ljust(70, "=")
    lines = [
        "",
        "",
        "",
        banner,
        "",
        f"[PROMPT] trace={trace_id} req={req_id} op={op} step={step} model={model}",
    ]
    if isinstance(payload, dict):
        payload_log_text = _format_prompt_payload_for_log(payload)
        kind = getattr(request_view, "kind", None)
        lines.append(f"[PAYLOAD] trace={trace_id} req={req_id} op={op} step={step} kind={kind or '-'} model={model}")
        lines.append(payload_log_text)
    lines.append(
        (
            f"[ERROR] trace={trace_id} req={req_id} op={op} step={step} elapsed={elapsed:.1f}s "
            f"type={type(error).__name__} message={error}"
        )
    )
    _PROMPT_LOGGER.error("\n".join(lines))


_refresh_runtime_limits()

# Also expose diagnostics under the MCP http_path (e.g. /mcp/diag) to avoid path confusion.
_DIAG_PREFIX: str = str(_CONFIG.get("mcp", {}).get("http_path") or "/mcp").rstrip("/")
if _DIAG_PREFIX == "":
    _DIAG_PREFIX = "/mcp"


_resolve_profile_if_configured = _service_factory._resolve_profile_if_configured
_retrieve_apimw_enabled_from_cfg = _service_factory._retrieve_apimw_enabled_from_cfg
_apimw_cadence_from_cfg = _service_factory._apimw_cadence_from_cfg
_apimw_memory_count_from_cfg = _service_factory._apimw_memory_count_from_cfg
_apimw_random_count_from_cfg = _service_factory._apimw_random_count_from_cfg
_consolidation_interval_days_from_cfg = _service_factory._consolidation_interval_days_from_cfg
_merge_llm_profiles = _service_factory._merge_llm_profiles
_clear_cached_services = _service_factory._clear_cached_services


def _get_service_from_payload(payload: dict[str, Any], *, operation: str | None = None):
    return _service_factory._get_service_from_payload(
        payload,
        config=_CONFIG,
        default_llm_profiles_from_server_config=_default_llm_profiles_from_server_config,
        database_config_from_cfg=_database_config_from_cfg,
        blob_config_from_cfg=_blob_config_from_cfg,
        normalize_sqlite_dsn=_normalize_sqlite_dsn,
        sqlite_dsn_for_scope=_sqlite_dsn_for_scope,
        sqlite_file_from_dsn=_sqlite_file_from_dsn,
        extract_scope=_extract_scope,
        payload_signature=_payload_signature,
        min_chunk_tokens=_MIN_CHUNK_TOKENS,
        log_prompts=_LOG_PROMPTS,
        prompt_log_before=_prompt_log_before,
        prompt_log_after=_prompt_log_after,
        prompt_log_on_error=_prompt_log_on_error,
        st_user_model=STUserModel,
        logger=logger,
        operation=operation,
    )


# ==== Payload & scope extraction ====


def _record_call(
    op: str, payload: dict[str, Any] | None, *, ok: bool, info: Any = None, error: str | None = None
) -> None:
    try:
        scope = None
        if isinstance(payload, dict):
            u = payload.get("user")
            if isinstance(u, dict):
                scope = u
            else:
                scope = _extract_scope(payload) or None
        item = {
            "t": time.time(),
            "op": op,
            "ok": ok,
            "scope": scope,
            "info": info,
            "error": error,
        }
        _LAST_CALLS.append(item)
    except Exception:
        logger.debug("record_call telemetry append failed", exc_info=True)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None:
        marker = id(current)
        if marker in seen:
            break
        seen.add(marker)
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _timeout_cause(exc: BaseException) -> BaseException | None:
    for err in _iter_exception_chain(exc):
        if isinstance(err, (TimeoutError, asyncio.TimeoutError)):
            return err
        name = type(err).__name__.lower()
        if "timeout" in name:
            return err
    return None


def _raise_upstream_http_error(exc: Exception, *, op: str) -> None:
    timeout = _timeout_cause(exc)
    if timeout is not None:
        detail = f"upstream timeout during {op}: {type(timeout).__name__}: {timeout}"
        raise HTTPException(status_code=504, detail=detail) from exc
    raise HTTPException(status_code=500, detail="Internal Server Error. Check server logs.") from exc


# ==== SQLite scope helpers ====

def _sqlite_current_path(
    user_id: str | None = None,
    soul_id: str | None = None,
) -> Path | None:
    try:
        return _sqlite_scope.sqlite_current_path(
            user_id=user_id,
            soul_id=soul_id,
            storage_status=_STORAGE_STATUS,
            config=_CONFIG,
            sqlite_dsn_for_scope=_sqlite_dsn_for_scope,
            sqlite_file_from_dsn=_sqlite_file_from_dsn,
        )
    except _SoulIdError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _sqlite_build_scope_where(
    cols: list[str],
    user_id: str | None,
    soul_id: str | None,
    conversation_id: str | None,
) -> tuple[str, list[Any]]:
    return _sqlite_scope.sqlite_build_scope_where(
        cols,
        user_id,
        soul_id,
        conversation_id,
    )


def _sqlite_file_info(p: Path) -> dict[str, Any]:
    return _sqlite_scope.sqlite_file_info(p)


def _conversation_state_from_row(row: sqlite3.Row | None, *, con: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    state = _conversation_state_from_row_impl(row)
    if state is not None and con is not None:
        state.update(_soul_state.read(con))
    return state


def _write_conversation_state(
    conversation_id: str,
    *,
    soul_id: str | None = None,
    user_id: str | None = None,
    updates: Mapping[str, Any] | None = None,
    connection: sqlite3.Connection | None = None,
) -> tuple[dict[str, Any], Path]:
    return _sqlite_scope.write_conversation_state(
        conversation_id,
        soul_id=soul_id,
        user_id=user_id,
        updates=updates,
        write_conversation_state_impl=_write_conversation_state_impl,
        sqlite_current_path=_sqlite_current_path,
        connection=connection,
        resolve_source_checkpoint=_resolve_web_source_checkpoint,
    )


def _ensure_whatsapp_outbounds_schema(con: sqlite3.Connection) -> None:
    _whatsapp_outbounds._ensure_whatsapp_outbounds_schema(con)


def _sqlite_has_rows_quietly(
    db_path: Path,
    *,
    table: str,
    where_sql: str,
    params: tuple[Any, ...],
) -> bool:
    return _whatsapp_outbounds._sqlite_has_rows_quietly(
        db_path,
        table=table,
        where_sql=where_sql,
        params=params,
    )


def _insert_whatsapp_outbound(
    *,
    user_id: str,
    soul_id: str,
    origin_conversation_id: str,
    target: str,
    response_text: str,
    media_path: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    connection: sqlite3.Connection | None = None,
) -> str:
    return _whatsapp_outbounds._insert_whatsapp_outbound(
        user_id=user_id,
        soul_id=soul_id,
        origin_conversation_id=origin_conversation_id,
        target=target,
        response_text=response_text,
        media_path=media_path,
        metadata=metadata,
        connection=connection,
        sqlite_current_path=_sqlite_current_path,
    )


def _activity_message_rows(
    con: sqlite3.Connection,
    *,
    user_id: str,
    soul_id: str,
    since_cursor: int,
    recent_fallback_messages: int,
) -> list[dict[str, Any]]:
    return _activity_messages.activity_message_rows(
        con,
        user_id=user_id,
        soul_id=soul_id,
        since_cursor=since_cursor,
        recent_fallback_messages=recent_fallback_messages,
    )


def _load_activity_tail_for_ai(
    con: sqlite3.Connection,
    *,
    user_id: str,
    soul_id: str,
) -> list[dict[str, Any]]:
    return _activity_messages.load_activity_tail_for_ai(
        con,
        user_id=user_id,
        soul_id=soul_id,
        recent_fallback_messages=TURN_HISTORY_WINDOW_MESSAGES,
    )


def _record_activity_message(
    *,
    user_id: str,
    soul_id: str,
    recap: str,
    platform_name: str = "Claude Code",
    happened_at: datetime | None = None,
    connection: sqlite3.Connection | None = None,
) -> bool:
    return _activity_messages.record_activity_message(
        user_id=user_id,
        soul_id=soul_id,
        recap=recap,
        platform_name=platform_name,
        happened_at=happened_at,
        sqlite_current_path=_sqlite_current_path,
        logger=logger,
        connection=connection,
    )


def _activity_recap_from_contract(contract: dict[str, Any]) -> str:
    return _activity_messages.activity_recap_from_contract(contract)


def _claim_whatsapp_outbounds(
    *,
    user_id: str,
    soul_id: str,
    claimed_by: str,
    limit: int = 10,
    claim_timeout_seconds: int = 300,
) -> list[dict[str, Any]]:
    return _whatsapp_outbounds._claim_whatsapp_outbounds(
        user_id=user_id,
        soul_id=soul_id,
        claimed_by=claimed_by,
        limit=limit,
        claim_timeout_seconds=claim_timeout_seconds,
        sqlite_current_path=_sqlite_current_path,
    )


def _mark_whatsapp_outbound(
    *,
    user_id: str,
    soul_id: str,
    outbound_id: str,
    status: str,
    claimed_at: str,
    provider_message_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return _whatsapp_outbounds._mark_whatsapp_outbound(
        user_id=user_id,
        soul_id=soul_id,
        outbound_id=outbound_id,
        status=status,
        claimed_at=claimed_at,
        provider_message_id=provider_message_id,
        error=error,
        sqlite_current_path=_sqlite_current_path,
    )


def _ensure_free_turn_followups_schema(con: sqlite3.Connection) -> None:
    _free_turn._ensure_free_turn_followups_schema(con)


def _parse_free_turn_follow_up_at(raw: str) -> datetime | None:
    return _free_turn._parse_free_turn_follow_up_at(
        raw,
        server_timezone=_memorize_endpoint.server_timezone,
    )


def _free_turn_followup_payload(safe: dict[str, Any]) -> dict[str, Any]:
    return _free_turn._free_turn_followup_payload(safe)


def _schedule_free_turn_follow_up(
    *,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    continue_at: str,
    continue_reason: str,
    safe_payload: dict[str, Any],
    turn_id: str | None = None,
) -> str | None:
    return _free_turn._schedule_free_turn_follow_up(
        user_id=user_id,
        soul_id=soul_id,
        conversation_id=conversation_id,
        continue_at=continue_at,
        continue_reason=continue_reason,
        safe_payload=safe_payload,
        turn_id=turn_id,
        parse_free_turn_follow_up_at=_parse_free_turn_follow_up_at,
        sqlite_current_path=_sqlite_current_path,
        sqlite_ensure_nonempty=_sqlite_ensure_nonempty,
        sqlite_connect=_sqlite_connect,
        json_to_db=_json_to_db,
        logger=logger,
    )


def _free_turn_followup_db_paths() -> list[Path]:
    return _free_turn._free_turn_followup_db_paths(
        storage_status=_STORAGE_STATUS,
        config=_CONFIG,
        sqlite_dir_from_cfg=_sqlite_dir_from_cfg,
    )


def _claim_due_free_turn_followups(
    db_path: Path,
    *,
    now: datetime,
    limit: int = 5,
    claim_timeout_seconds: int = 7200,
) -> list[dict[str, Any]]:
    return _free_turn._claim_due_free_turn_followups(
        db_path,
        now=now,
        limit=limit,
        claim_timeout_seconds=claim_timeout_seconds,
        json_from_db=_json_from_db,
        sqlite_connect=_sqlite_connect,
        sqlite_has_rows_quietly=_sqlite_has_rows_quietly,
    )


def _mark_free_turn_followup(
    db_path: Path,
    followup_id: str,
    *,
    status: str,
    error: str | None = None,
    connection: sqlite3.Connection | None = None,
) -> None:
    _free_turn._mark_free_turn_followup(
        db_path,
        followup_id,
        status=status,
        error=error,
        connection=connection,
        sqlite_connect=_sqlite_connect,
    )


async def _run_free_turn_followup(row: dict[str, Any], db_path: Path) -> None:
    await _free_turn._run_free_turn_followup(
        row,
        db_path,
        mark_inflight=_mark_inflight,
        free_turn_follow_up_inflight=_FREE_TURN_FOLLOW_UP_INFLIGHT,
        conversation_retrieve=conversation_retrieve,
        conversation_turn=_scheduled_conversation_turn,
        build_prompt_override_payload=_mcp_tools.build_prompt_override_payload,
        insert_whatsapp_outbound=_insert_whatsapp_outbound,
        mark_free_turn_followup=_mark_free_turn_followup,
        clear_inflight=_clear_inflight,
        require_owner=lambda user_id: _owner.require_owner(_CONFIG, user_id),
        logger=logger,
        sqlite_connect=_sqlite_connect,
    )


async def _scheduled_conversation_turn(
    conversation_id: str, payload: dict[str, Any], *, publish_reply: Callable[[dict[str, Any]], None],
) -> Any:
    token = _TURN_PRESERVE_UNDO.set(True)
    publisher_token = _TURN_REPLY_PUBLISHER.set(publish_reply)
    try:
        return await conversation_turn(conversation_id, payload)
    finally:
        _TURN_REPLY_PUBLISHER.reset(publisher_token)
        _TURN_PRESERVE_UNDO.reset(token)


async def _run_due_free_turn_followups_once() -> int:
    with _STATE_LOCK:
        if _SHUTDOWN_STATE["draining"]:
            return 0
    if _owner.read_owner(_CONFIG) is None:
        return 0
    return await _free_turn._run_due_free_turn_followups_once(
        free_turn_followup_db_paths=_free_turn_followup_db_paths,
        claim_due_free_turn_followups=_claim_due_free_turn_followups,
        run_free_turn_followup=_run_free_turn_followup,
    )


async def _free_turn_followup_scheduler() -> None:
    await _free_turn._free_turn_followup_scheduler(
        run_due_free_turn_followups_once=_run_due_free_turn_followups_once,
        logger=logger,
    )


# ==== Retrieve payload helpers ====

_extract_retrieve_where = _retrieve_orchestration._extract_retrieve_where


# ==== Turn prompt context builders ====

_build_retrieve_identity_context = _retrieve_orchestration._build_retrieve_identity_context
_build_retrieve_soul_context_queries = _retrieve_orchestration._build_retrieve_soul_context_queries


def _load_turn_state_and_soul_card(
    conversation_id: str,
    *,
    user_id: str,
    soul_id: str,
) -> tuple[dict[str, Any], str | None, Path | None]:
    db_path = _sqlite_current_path(user_id, soul_id)
    state_row: dict[str, Any] | None = None
    soul = _soul_state.defaults()
    if db_path is not None and db_path.exists():
        con = _sqlite_connect(db_path)
        try:
            con.row_factory = sqlite3.Row
            _sqlite_ensure_conversation_state_schema(con)
            state_row = _conversation_state_from_row(
                _conversation_state_row(
                    con, conversation_id, user_id=user_id, soul_id=soul_id
                )
            )
            soul = _soul_state.read(con)
        finally:
            con.close()
    if state_row is None:
        state_row = _conversation_state_empty(conversation_id, soul_id=soul_id, user_id=user_id)
    state_row.update(soul)
    narrative = str(soul.get("narrative_self") or "").strip()
    soul_card = narrative or None
    return state_row, soul_card, db_path


# ==== Memorize execution helpers ====

async def _prepare_annulment_memories(
    *,
    svc: MemoryService,
    intentions_before: Any,
    annulments: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if not annulments:
        return []

    intentions = _validate_intentions(intentions_before)
    by_id = {item["id"]: item for item in intentions}

    event_at = datetime.now(UTC)
    candidates: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for row in annulments:
        intention_id = row["intention_id"]
        if intention_id in seen_ids:
            continue
        intention = by_id.get(intention_id)
        if intention is None:
            continue
        summary = f'On {event_at.astimezone().date().isoformat()}, I marked "{intention["text"]}" as {row["status"]}.'
        note = row["note"]
        if note:
            summary = f"{summary} Note: {note}"
        seen_ids.add(intention_id)
        candidates.append((intention_id, summary))

    if not candidates:
        return []

    summaries = [summary for _, summary in candidates]
    embeddings = await svc.embed(summaries, profile="embedding")
    if len(embeddings) != len(summaries):
        raise ValueError("Annulment embedding count does not match summaries")
    return [
        {
            "intention_id": intention_id,
            "summary": summary,
            "embedding": embedding,
            "happened_at": event_at,
        }
        for (intention_id, summary), embedding in zip(candidates, embeddings, strict=True)
    ]


@contextmanager
def _annulment_write_session(service: MemoryService, prepared: list[dict[str, Any]]):
    if not prepared:
        yield None, None
        return
    session_cm = service._sqlite_write_session(service.database)
    if session_cm is None:
        raise RuntimeError("Annulment apply requires SQLite")
    with session_cm as session:
        connection = session.connection()
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        con = connection.connection.driver_connection
        previous_row_factory = con.row_factory
        try:
            con.row_factory = sqlite3.Row
            yield session, con
        finally:
            con.row_factory = previous_row_factory
        session.commit()


def _persist_annulment_memories(
    *,
    svc: MemoryService,
    scope: dict[str, Any],
    conversation_id: str,
    prepared: list[dict[str, Any]],
    session: Any,
) -> list[str]:
    conversation_id = _canonical_conversation_id(conversation_id)
    if not prepared:
        return []
    soul_label = str(scope.get("soul_id") or "").strip()
    soul_slug = re.sub(r"[^a-z0-9]+", "_", soul_label.lower()).strip("_") or "soul"
    created_ids: list[str] = []
    for row in prepared:
        item = svc.database.memory_item_repo.create_item(
            resource_id=None,
            memory_type="reflection",
            summary=row["summary"],
            embedding=row["embedding"],
            user_data=scope,
            source_role="soul",
            speaker_id=f"soul:{soul_slug}",
            speaker_label=soul_label or "soul",
            happened_at=row["happened_at"],
            conversation_id=conversation_id,
            session=session,
        )
        created_ids.append(str(item.id))
    return created_ids


def _persist_actual_annulments(
    *,
    svc: MemoryService,
    scope: dict[str, Any],
    conversation_id: str,
    current_intentions: list[dict[str, str]],
    annulment_ids: list[str],
    prepared: list[dict[str, Any]],
    session: Any,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[str]]:
    next_intentions, removed = _remove_intentions(current_intentions, annulment_ids)
    removed_ids = {row["item"]["id"] for row in removed}
    if removed_ids - {row["intention_id"] for row in prepared}:
        raise ValueError("Removed intention has no prepared completion memory")
    memory_ids = _persist_annulment_memories(
        svc=svc,
        scope=scope,
        conversation_id=conversation_id,
        prepared=[
            row
            for row in prepared
            if row["intention_id"] in removed_ids
        ],
        session=session,
    )
    return next_intentions, removed, memory_ids


def _annulment_service_current(service: MemoryService, scope: dict[str, Any]) -> bool:
    fingerprint = getattr(service, "_storage_fingerprint", None)
    if fingerprint is None:
        return False
    identity = _apimw._apimw_database_identity(_sqlite_current_path(scope["user_id"], scope["soul_id"]))
    return identity is not None and identity == (
        Path(fingerprint["path"]), fingerprint["dev"], fingerprint["ino"], fingerprint["version"],
    )


def _save_actual_annulments(
    *,
    service: MemoryService,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    current_intentions: list[dict[str, str]],
    annulment_ids: list[str],
    prepared: list[dict[str, Any]],
) -> list[str]:
    scope = {"user_id": user_id, "soul_id": soul_id}
    if prepared and not _annulment_service_current(service, scope):
        service = _get_service_from_payload({"user": scope})
    with _annulment_write_session(service, prepared) as (session, con):
        if con is not None:
            current_intentions = _validate_intentions(_soul_state.read(con).get("intentions_active"))
        next_intentions, removed, memory_ids = _persist_actual_annulments(
            svc=service,
            scope=scope,
            conversation_id=conversation_id,
            current_intentions=current_intentions,
            annulment_ids=annulment_ids,
            prepared=prepared,
            session=session,
        )
        if not removed:
            return []
        _write_conversation_state(
            conversation_id,
            soul_id=soul_id,
            user_id=user_id,
            updates={"intentions_active": next_intentions},
            connection=con,
        )
    return memory_ids


async def _apply_free_turn_annulments(
    *,
    service: MemoryService,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    annulments: list[dict[str, str]],
) -> list[str]:
    if not annulments:
        return []
    state_before, _, _ = _load_turn_state_and_soul_card(
        conversation_id,
        user_id=user_id,
        soul_id=soul_id,
    )
    prepared = await _prepare_annulment_memories(
        svc=service,
        intentions_before=state_before.get("intentions_active"),
        annulments=annulments,
    )
    state_lock = _get_memorize_lock(_memorize_lock_key(user_id, soul_id))
    async with state_lock:
        latest, _, _ = _load_turn_state_and_soul_card(
            conversation_id,
            user_id=user_id,
            soul_id=soul_id,
        )
        return _save_actual_annulments(
            service=service,
            user_id=user_id,
            soul_id=soul_id,
            conversation_id=conversation_id,
            current_intentions=_validate_intentions(latest.get("intentions_active")),
            annulment_ids=[row["intention_id"] for row in annulments],
            prepared=prepared,
        )


# ==== Retrieve & APIMW pipeline ====

async def _run_retrieve(
    payload: dict[str, Any],
    *,
    conversation_id: str | None = None,
    anchor_context: str | None = None,
    service: Any = None,
) -> dict[str, Any]:
    scope = _extract_retrieve_where(_safe_payload(payload)) or {}
    uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not uid or not sid:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    _require_soul_active(uid, sid)
    return await _retrieve_orchestration._run_retrieve(
        payload,
        conversation_id=conversation_id,
        anchor_context=anchor_context,
        safe_payload=_safe_payload,
        extract_conversation_id=_extract_conversation_id,
        get_service_from_payload=_get_service_from_payload,
        parse_as_of_datetime=_parse_as_of_datetime,
        sqlite_current_path=_sqlite_current_path,
        sqlite_connect=_sqlite_connect,
        sqlite_ensure_conversation_state_schema=_sqlite_ensure_conversation_state_schema,
        conversation_state_from_row=_conversation_state_from_row,
        conversation_state_row=_conversation_state_row,
        soul_state_read=_soul_state.read,
        write_conversation_state=_write_conversation_state,
        procedural_module=_procedural,
        procedural_yaml_dir=_procedural_yaml_dir,
        procedural_db_path=_procedural_db_path,
        config=_CONFIG,
        logger=logger,
        service=service,
    )


def _paid_work_state(user_id: str, soul_id: str) -> dict[str, Any]:
    path = _sqlite_current_path(user_id, soul_id)
    if path is None or not path.exists():
        return _soul_state.defaults()
    con = _sqlite_connect(path)
    try:
        con.row_factory = sqlite3.Row
        return _soul_state.read(con)
    finally:
        con.close()


def _soul_import_state(user_id: str, soul_id: str) -> tuple[str | None, dict[str, Any]]:
    path = _sqlite_current_path(user_id, soul_id)
    if path is None or not path.exists():
        return None, {}
    con = _sqlite_connect(path)
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'conversations'").fetchone():
            return None, {}
        row = con.execute(
            "SELECT conversation_id, import_state FROM conversations WHERE user_id = ? AND soul_id = ? "
            "AND conversation_id LIKE 'import:dm:%' AND import_state IS NOT NULL",
            (user_id, soul_id),
        ).fetchone()
        return (row[0], json.loads(row[1])) if row else (None, {})
    finally:
        con.close()


def _soul_activity_pause(user_id: str, soul_id: str, state: dict[str, Any] | None = None,
                         *, import_handoff: bool = False) -> str | None:
    reason = _soul_state.activity_pause(
        _paid_work_state(user_id, soul_id) if state is None else state,
        memorize_running=_FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(user_id, soul_id)) is False,
        consolidation_running=_CONSOLIDATION_RUNNING.get((user_id, soul_id)) is False,
    )
    if reason:
        return reason
    _cid, record = _soul_import_state(user_id, soul_id)
    if record.get("error") and (
        _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(user_id, soul_id)) is not True
        or _import_routes.import_retry_running(sys.modules[__name__], _memorize_lock_key(user_id, soul_id))
    ):
        return "Import failed. Retry in Echo."
    if record.get("ordinary_waiting") and not import_handoff:
        return "Waiting for import before Memorize." if record["stage"] != "complete" else "Waiting for Memorize after import."
    return None


def _require_soul_active(user_id: str, soul_id: str, *, import_handoff: bool = False) -> None:
    reason = _soul_activity_pause(user_id, soul_id, import_handoff=import_handoff)
    if reason:
        raise HTTPException(status_code=409, detail={
            "code": "soul_paused", "soul_id": soul_id,
            "message": f"{soul_id} is paused. Retry in OpenAlma launcher.", "reason": reason,
        })


def _set_background_error(
    conversation_id: str,
    *,
    soul_id: str,
    user_id: str,
    code: str,
    detail: str,
) -> None:
    msg = f"{code}: {detail}".strip()[:300]
    _write_conversation_state(
        conversation_id,
        soul_id=soul_id,
        user_id=user_id,
        updates={
            "last_background_error": msg,
            "last_background_error_at": datetime.now(UTC).isoformat(),
        },
    )


_APIMW_BACKGROUND_ERROR_PREFIXES = (
    "apimw_synthesis_parse_failed:",
    "apimw_failed:",
)


def _clear_background_error_if_apimw_owned(
    conversation_id: str,
    *,
    soul_id: str,
    user_id: str,
) -> None:
    state_row, _, _db_path = _load_turn_state_and_soul_card(
        conversation_id,
        user_id=user_id,
        soul_id=soul_id,
    )
    existing = str((state_row or {}).get("last_background_error") or "").strip()
    if not existing:
        return
    if not any(existing.startswith(prefix) for prefix in _APIMW_BACKGROUND_ERROR_PREFIXES):
        return
    _write_conversation_state(
        conversation_id,
        soul_id=soul_id,
        user_id=user_id,
        updates={
            "last_background_error": None,
            "last_background_error_at": None,
        },
    )




# =============================================================================
# HTTP ENDPOINTS
# =============================================================================


# ---- Health, version, diag, shutdown ----
_admin_routes.register_admin_routes(
    app,
    diag_prefix=_DIAG_PREFIX,
    build_id=_BUILD_ID,
    server_instance_id=_SERVER_INSTANCE_ID,
    server_started_at_unix=_SERVER_STARTED_AT_UNIX,
    startup_warnings=_STARTUP_WARNINGS,
    storage_status=_STORAGE_STATUS,
    get_config=lambda: _CONFIG,
    get_storage_dir=_get_storage_dir,
    is_ephemeral_db=_is_ephemeral_db,
    config_path=_config_path,
    services_cached=_service_factory._services_cached,
    mcp_enabled=lambda: _has_mcp,
    shutdown_snapshot=_shutdown_snapshot,
    begin_shutdown_drain=lambda **kwargs: _mentra_routes.begin_shutdown_drain(
        lambda: _begin_shutdown_drain(**kwargs)
    ),
    schedule_shutdown=_schedule_shutdown,
    last_calls=_LAST_CALLS,
    last_http=_LAST_HTTP,
    sqlite_current_path=_sqlite_current_path,
    sqlite_file_info=_sqlite_file_info,
    sqlite_connect=_sqlite_connect,
    sqlite_pragmas=_sqlite_pragmas,
    sqlite_table_columns=_sqlite_table_columns,
    sqlite_build_scope_where=_sqlite_build_scope_where,
    logger=logger,
)
def _load_mentra_current_history(
    *, user_id: str, soul_id: str, conversation_id: str
) -> list[dict[str, Any]]:
    db_path = _sqlite_current_path(user_id, soul_id)
    if db_path is None:
        raise RuntimeError("Mentra soul database path could not be resolved")
    con = _sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        _sqlite_ensure_conversation_state_schema(con)
        state = _conversation_state_from_row(
            _conversation_state_row(
                con, conversation_id, user_id=user_id, soul_id=soul_id
            )
        )
        digest_cursor = _effective_digest_cursor_from_row(state)
    finally:
        con.close()
    return _conversation_sources.load_mentra_tail(
        storage_dir=_conversation_sources.mentra_storage_dir(),
        user_id=user_id,
        soul_id=soul_id,
        conversation_id=conversation_id,
        since_cursor=digest_cursor,
        recent_fallback_messages=_message_log.DEFAULT_CROSS_RECENT_FALLBACK_MESSAGES,
        include_floor_without_new=True,
    )


def _current_history_for_ai(
    conversation_id: str, user_id: str, soul_id: str,
    history: list[dict[str, Any]], state: dict[str, Any] | None,
    *, is_live_turn: bool = False,
) -> list[dict[str, Any]]:
    if _sillytavern_source_deleted(conversation_id, user_id, soul_id):
        return []
    policy = _cross_history._source_memorize_policy(
        conversation_id, {"memorize_chat": (state or {}).get("memorize_chat")},
    )
    if policy is None:
        return []
    if policy is False:
        state = state or _load_turn_state_and_soul_card(
            conversation_id, user_id=user_id, soul_id=soul_id,
        )[0]
        try:
            return _cross_history._load_background_tail_from_source(
                conversation_id, state, user_id=user_id, soul_id=soul_id,
            )
        except (OSError, sqlite3.Error, RuntimeError, ValueError, HTTPException) as exc:
            if not is_live_turn:
                raise
            logger.error("Live background source read failed for %s; using bounded payload history: %s",
                         conversation_id, exc, exc_info=True)
            if not _message_log.derive_source_label(conversation_id).startswith("whatsapp:"):
                cursor, _, _ = _cross_history._resolve_background_cursor(conversation_id, state)
                return _conversation_sources.slice_tail_with_floor(
                    history, since_cursor=cursor, recent_fallback_messages=0,
                )[-TURN_HISTORY_WINDOW_MESSAGES:]
            floor = max((value for value in (
                state.get("rolling_summary_cursor_ts"),
                state.get("digest_cursor_ts") if state.get("last_memorize_at") else None,
            ) if value is not None), default=None)
            return _turn_history_with_floor(history, -1, floor)
    if not history:
        return []
    _, hermes_home, _, _ = _resolve_cross_source_paths()
    try:
        cursor, floor, _ = _resolve_source_cursor(
            conversation_id, _effective_digest_cursor_from_row(state),
            (state or {}).get("digest_cursor_source_message_id"),
            (state or {}).get("digest_cursor_ts"), rolling=False,
            hermes_home_path=hermes_home,
        )
    except Exception as exc:
        cause = exc.__cause__ if isinstance(exc, HTTPException) else exc
        if (not is_live_turn or not _message_log.derive_source_label(conversation_id).startswith("whatsapp:")
                or not _conversation_sources.is_source_unavailable_error(cause)
                or (isinstance(exc, HTTPException) and exc.status_code != 409)):
            raise
        logger.error("Live WhatsApp source read failed for %s; using payload history: %s",
                     conversation_id, exc, exc_info=True)
        cursor, floor = -1, (state or {}).get("digest_cursor_ts")
    return _turn_history_with_floor(history, cursor, floor)


def _load_mentra_cross_chat_context(
    *, user_id: str, soul_id: str, conversation_id: str
) -> str:
    current_tail = _load_mentra_current_history(
        user_id=user_id,
        soul_id=soul_id,
        conversation_id=conversation_id,
    )
    db_path = _sqlite_current_path(user_id, soul_id)
    if db_path is None:
        raise RuntimeError("Mentra soul database path could not be resolved")
    con = _sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        _sqlite_ensure_conversation_state_schema(con)
        cross_tail = _cross_history._load_cross_tail_with_activities_from_sources(
            con,
            user_id=user_id,
            soul_id=soul_id,
            exclude_conversation_id=conversation_id,
        )
    finally:
        con.close()
    return _cross_history._format_all_chat_history_for_ai(
        current_history=current_tail,
        cross_tail=cross_tail,
        conversation_id=conversation_id,
        soul_id=soul_id,
        mark_current_chat=False,
        user_id=user_id,
        user_name=_souls.read_soul_name(db_path),
    )


_require_local_owner_access = _owner.require_local_owner_access


_souls.register_soul_routes(app, get_config=lambda: _CONFIG)
_owner.register_owner_routes(
    app,
    get_config=lambda: _CONFIG,
    dependencies=[Depends(_require_local_owner_access)],
)

_mentra_routes.register_mentra_routes(
    app,
    get_config=lambda: _CONFIG,
    read_config=lambda: json.loads(_config_path().read_text(encoding="utf-8")),
    is_draining=lambda: bool(_shutdown_snapshot()["draining"]),
    update_config=lambda body: _update_config(body),
    get_activity_pause=lambda uid, sid: _soul_activity_pause(uid, sid),
    get_service_from_scope=lambda scope: _get_service_from_payload({"user": scope}),
    load_turn_state_and_soul_card=_load_turn_state_and_soul_card,
    build_identity_context=lambda soul_id: _build_retrieve_identity_context(
        soul_id, memory_search_available=False
    ),
    load_cross_chat_context=_load_mentra_cross_chat_context,
    load_current_history=_load_mentra_current_history,
    conversation_retrieve=lambda conversation_id, payload: _mentra_conversation_retrieve(
        conversation_id, payload
    ),
    record_call=_record_call,
    log_prompt=_log_mentra_prompt,
    get_storage_dir=lambda: _conversation_sources.mentra_storage_dir(),
    get_soul_lock=lambda user_id, soul_id: _get_memorize_lock(
        _memorize_lock_key(user_id, soul_id)
    ),
    write_conversation_state=_write_conversation_state,
    prepare_auto_memorize=lambda *args, **kwargs: _prepare_auto_memorize(*args, **kwargs),
    schedule_auto_memorize=lambda payload, cid, uid, soul_id, safe, history_full: _schedule_auto_memorize(
        payload,
        _auto_memorize_scope(cid, uid, soul_id, safe, history_full),
    ),
    get_resource_storage_dir=lambda: _get_storage_dir(_CONFIG),
    background_tasks=_BACKGROUND_TASKS,
    memorize_lock_key=_memorize_lock_key,
    memorize_inflight=_FORCED_MEMORIZE_INFLIGHT,
    consolidation_running=_CONSOLIDATION_RUNNING,
    finish_memorize_claim=lambda marker, success: _finish_memorize_claim(marker, success),
    set_background_error=_set_background_error,
    prepare_annulment_memories=_prepare_annulment_memories,
    save_actual_annulments=_save_actual_annulments,
)


async def _mentra_conversation_retrieve(
    conversation_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    token = _MENTRA_RECALL_ACTIVE.set(True)
    try:
        return await conversation_retrieve(conversation_id, payload)
    finally:
        _MENTRA_RECALL_ACTIVE.reset(token)


# ---- Config endpoints ----

@app.get("/config", operation_id="get_config")
async def get_config(include_secrets: bool = False):
    return JSONResponse(
        content={"ok": True, "config": _mask_config(_CONFIG, include_llm_secret=include_secrets)}
    )


@app.post("/config", operation_id="set_config")
async def set_config(req: Request):
    try:
        body = await req.json()
    except Exception as exc:
        logger.exception("config.set failed")
        raise HTTPException(status_code=400, detail="Internal Server Error. Check server logs.") from exc
    config = _update_config(body)
    return JSONResponse(content={"ok": True, "config": _mask_config(config)})


def _update_config(body: dict[str, Any]) -> dict[str, Any]:
    global _CONFIG
    try:
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Config must be a JSON object")
        current = json.loads(_config_path().read_text(encoding="utf-8"))
        merged = _merge_model_config(current, body)
        _save_config(merged)
        _CONFIG = merged
        _refresh_runtime_limits()
        _ensure_storage_paths(_CONFIG)
        _clear_cached_services()
        return _CONFIG
    except HTTPException as he:
        logger.warning("config.set refused (HTTP %s)", he.status_code)
        _record_call(
            "config.set", body if isinstance(body, dict) else None, ok=False, error=str(getattr(he, "detail", he))
        )
        raise
    except Exception as exc:
        logger.exception("config.set failed")
        raise HTTPException(status_code=400, detail="Internal Server Error. Check server logs.") from exc


@app.post("/reload", operation_id="reload")
async def reload_config():
    global _CONFIG
    _CONFIG = _load_config()
    _refresh_runtime_limits()
    _clear_cached_services()
    return JSONResponse(content={"ok": True})


@app.get("/", operation_id="root")
async def root():
    """Serve memU-ui if bundled next to the server, otherwise show a JSON health stub."""
    try:
        bundle_root = Path(__file__).resolve().parents[2]
        ui_index = bundle_root / "memu-ui" / "dist" / "index.html"
        if ui_index.exists():
            return FileResponse(str(ui_index))
    except OSError:
        logger.debug("root UI index lookup failed", exc_info=True)
    return {"message": "mcp-memu-server", "mcp": "enabled" if _has_mcp else "disabled"}


# ---- Chat storage & sleep-gap helpers ----

def _read_list(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8")
    obj = json.loads(raw) if raw.strip() else []
    return [m for m in obj if isinstance(m, dict)] if isinstance(obj, list) else []


_split_indices_by_sleep = _memorize_endpoint.split_indices_by_sleep


def _find_chat_dir_for_conversation(chats_dir: Path, uid: str, soul_id: str, conversation_id: str) -> Path | None:
    return _memorize_endpoint.find_chat_dir_for_conversation(
        chats_dir,
        uid,
        soul_id,
        conversation_id,
    )


def _unmemorized_sleep_gap_detected(
    history: list[dict[str, Any]],
    digest_cursor: Any,
    _safe: dict[str, Any],
    *,
    min_chunk_tokens: int | None = None,
) -> bool:
    return _memorize_endpoint.unmemorized_sleep_gap_detected(
        history,
        digest_cursor,
        logger=logger,
        min_chunk_tokens=_MIN_CHUNK_TOKENS if min_chunk_tokens is None else int(min_chunk_tokens),
        sleep_split_min_lull_seconds=_SLEEP_SPLIT_MIN_LULL_SECONDS,
    )


def _make_consolidation_deps() -> ConsolidationDeps:
    return ConsolidationDeps(
        sqlite_current_path=_sqlite_current_path,
        sqlite_ensure_nonempty=_sqlite_ensure_nonempty,
        sqlite_connect=_sqlite_connect,
        sqlite_ensure_conversation_state_schema=_sqlite_ensure_conversation_state_schema,
        conversation_state_row=_conversation_state_row,
        conversation_state_from_row=_conversation_state_from_row,
        write_conversation_state=_write_conversation_state,
        get_storage_dir=_get_storage_dir,
        config=_CONFIG,
        find_chat_dir_for_conversation=_find_chat_dir_for_conversation,
        read_list=_read_list,
        normalize_text_list=_normalize_text_list,
        json_to_db=_json_to_db,
    )


TURN_HISTORY_WINDOW_MESSAGES = _cross_history.TURN_HISTORY_WINDOW_MESSAGES

def _resolve_cross_source_paths(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._resolve_cross_source_paths(*args, **kwargs)

def _resolve_whatsapp_web_source_config(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._resolve_whatsapp_web_source_config(*args, **kwargs)

def _load_soul_active_since(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_soul_active_since(*args, **kwargs)

def _current_whatsapp_active_since_for_soul(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._current_whatsapp_active_since_for_soul(*args, **kwargs)

def _filter_current_whatsapp_history_for_soul(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._filter_current_whatsapp_history_for_soul(*args, **kwargs)

def _degrade_live_whatsapp_history_after_filter_error(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._degrade_live_whatsapp_history_after_filter_error(*args, **kwargs)

def _source_id_matches_external(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._source_id_matches_external(*args, **kwargs)

def _filter_external_message_from_history(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._filter_external_message_from_history(*args, **kwargs)

def _load_current_whatsapp_history_from_source(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_current_whatsapp_history_from_source(*args, **kwargs)

def _prepare_current_whatsapp_history(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._prepare_current_whatsapp_history(*args, **kwargs)

def _stamp_assistant_display_name(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._stamp_assistant_display_name(*args, **kwargs)

def _load_tail_for_source_conversation(*args: Any, **kwargs: Any) -> Any:
    try:
        return _cross_history._load_tail_for_source_conversation(*args, **kwargs)
    except Exception as exc:
        cid = kwargs["conversation_id"]
        if not (_cross_history._whatsapp_source_unavailable(cid, exc)
                if _message_log.derive_source_label(cid).startswith("whatsapp:")
                else _conversation_sources.is_source_unavailable_error(exc)):
            raise
        raise HTTPException(status_code=409, detail=f"Chat source {kwargs['conversation_id']} is unavailable; restore it before retrying: {exc}") from exc

def _resolve_source_cursor(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._resolve_source_cursor(*args, **kwargs)

def _latest_saved_segment_display_ranges(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._latest_saved_segment_display_ranges(*args, **kwargs)

def _load_cross_tail_from_sources(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_cross_tail_from_sources(*args, **kwargs)

def _clear_last_display_segments_for_nonparticipants(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._clear_last_display_segments_for_nonparticipants(*args, **kwargs)

def _chat_label_for_prompt(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._chat_label_for_prompt(*args, **kwargs)

def _chat_label_from_history(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._chat_label_from_history(*args, **kwargs)

def _format_cross_tail_for_ai(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._format_cross_tail_for_ai(*args, **kwargs)

def _format_all_chat_history_for_ai(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._format_all_chat_history_for_ai(*args, **kwargs)

def _load_cross_tail_for_ai(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_cross_tail_for_ai(*args, **kwargs)

def _load_cross_tail_with_activities_from_sources(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_cross_tail_with_activities_from_sources(*args, **kwargs)

def _load_cross_memorize_tails_from_sources(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._load_cross_memorize_tails_from_sources(*args, **kwargs)

def _read_background_rolling_summaries_from_conversations(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._read_background_rolling_summaries_from_conversations(*args, **kwargs)

def _turn_history_with_floor(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._turn_history_with_floor(*args, **kwargs)

def _source_cursor_checkpoint(*args: Any, **kwargs: Any) -> Any:
    return _cross_history._source_cursor_checkpoint(*args, **kwargs)


async def _run_consolidation_pipeline_once(*, user_id: str, soul_id: str, historical: bool = False, **kwargs):
    out = await _consolidation_pipeline_once(user_id=user_id, soul_id=soul_id, historical=historical, **kwargs)
    if not historical and (out.get("status") == "ok" or
                           (out.get("status") == "skipped" and out.get("reason") == "not_due")):
        marker = _memorize_lock_key(user_id, soul_id)
        with _STATE_LOCK:
            recheck = None
            if marker not in _FORCED_MEMORIZE_INFLIGHT and not _soul_activity_pause(user_id, soul_id):
                recheck = _FORCED_MEMORIZE_RECHECK.pop(marker, None)
        if recheck is not None:
            # Let the caller finish reflection progress before the next run sets its progress.
            asyncio.get_running_loop().call_soon(_schedule_auto_memorize, recheck["payload"], recheck["scope"])
    return out


async def _run_consolidation_task(
    svc: Any,
    *,
    conversation_id: str,
    soul_id: str,
    uid: str,
    force: bool = False,
    selected_segments: set[tuple[str, str]] | None = None,
    progress_key: str | None = None,
    memorize_progress: dict[str, dict[str, Any]] | None = None,
    release_memorize_claim: bool = False,
    completed_memorize_failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if (uid, soul_id) in _CONSOLIDATION_RUNNING or (
        _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, soul_id)) is True
    ):
        if (
            progress_key and memorize_progress is not None
            and _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, soul_id)) is not True
            and memorize_progress.get(progress_key, {}).get("phase") != "consolidating"
        ):
            _memorize_endpoint._set_memorize_progress(
                memorize_progress,
                progress_key,
                active=False,
                last_result="skipped",
            )
        if release_memorize_claim:
            await _finish_memorize_claim(_memorize_lock_key(uid, soul_id), False)
        return {"ok": True, "status": "skipped", "reason": "in_progress"}
    if progress_key and memorize_progress is not None:
        _memorize_endpoint._set_memorize_progress(
            memorize_progress,
            progress_key,
            active=True,
            phase="consolidating",
            current=1,
            total=1,
        )
    success = False
    out: dict[str, Any] = {}
    try:
        deps = _make_consolidation_deps()
        state_lock = _get_memorize_lock(_memorize_lock_key(uid, soul_id))
        out = await _run_consolidation_pipeline_once(
            svc=svc,
            deps=deps,
            state_lock=state_lock,
            running=_CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=_load_cross_tail_for_ai,
            format_all_chat_history_for_ai=_format_all_chat_history_for_ai,
            conversation_id=conversation_id,
            soul_id=soul_id,
            user_id=uid,
            force=force,
            selected_segments=selected_segments,
        )
        if out.get("status") == "skipped":
            success = out.get("reason") == "not_due"
            if force and release_memorize_claim and out.get("reason") == "no_pending_segments":
                _write_conversation_state(conversation_id, user_id=uid, soul_id=soul_id, updates={
                    "last_consolidation_error": None, "last_consolidation_error_at": None,
                })
                success = True
            if progress_key and memorize_progress is not None:
                _memorize_endpoint._set_memorize_progress(
                    memorize_progress,
                    progress_key,
                    active=False,
                    last_result="skipped",
                )
            return {"ok": True, "status": "skipped", "reason": out.get("reason")}
        success = True
        if progress_key and memorize_progress is not None:
            _memorize_endpoint._set_memorize_progress(
                memorize_progress,
                progress_key,
                active=False,
                last_result="success",
            )
        return {"ok": True, "status": "ok", "result": out["result"]}
    except (Exception, asyncio.CancelledError) as exc:
        logger.exception("consolidation failed (non-fatal)")
        if progress_key and memorize_progress is not None:
            _memorize_endpoint._set_memorize_progress(
                memorize_progress,
                progress_key,
                active=False,
                last_result="failure",
                error=f"{type(exc).__name__}: {exc}",
            )
        if isinstance(exc, asyncio.CancelledError):
            raise
        return {"ok": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if progress_key and memorize_progress is not None:
            _MEMORIZE_CANCEL.discard(progress_key)
        try:
            if completed_memorize_failure is not None:
                con = _sqlite_connect(_sqlite_current_path(uid, soul_id))
                try:
                    con.row_factory = sqlite3.Row
                    con.execute("BEGIN IMMEDIATE")
                    state = _soul_state.read(con)
                    if state["memorize_failure"] == completed_memorize_failure and (
                        success or out.get("reason") == "no_pending_segments"
                        or _soul_state.consolidation_failure(state)
                    ):
                        _soul_state.write(con, {"memorize_failure": _patch_memorize_failure(con, None)})
                    con.commit()
                finally:
                    con.close()
            if success and force and release_memorize_claim:
                import_cid, imported = _soul_import_state(uid, soul_id)
                if imported.get("stage") == "complete" and imported.get("ordinary_waiting"):
                    release_memorize_claim = False
                    await _import_routes.run_waiting_memorize(
                        sys.modules[__name__], scoped={"user_id": uid, "soul_id": soul_id}, import_cid=import_cid,
                    )
        finally:
            if release_memorize_claim:
                await _finish_memorize_claim(_memorize_lock_key(uid, soul_id), success)


def _active_consolidation_failure(
    state: dict[str, Any],
) -> tuple[str | None, datetime | None]:
    error = str(state.get("last_consolidation_error") or "").strip() or None
    error_at = parse_iso_datetime(state.get("last_consolidation_error_at"))
    last_success_at = parse_iso_datetime(state.get("last_consolidation_at"))
    if error is None or error_at is None or (
        last_success_at is not None and error_at <= last_success_at
    ):
        return None, None
    return error, error_at


def _make_memorize_context() -> _memorize_endpoint.MemorizeContext:
    return _memorize_endpoint.MemorizeContext(
        get_memorize_lock=_get_memorize_lock,
        memorize_lock_key=_memorize_lock_key,
        write_conversation_state=_write_conversation_state,
        memorize_progress=_MEMORIZE_PROGRESS,
        memorize_cancel=_MEMORIZE_CANCEL,
        record_call=_record_call,
        logger=logger,
        min_chunk_tokens=_MIN_CHUNK_TOKENS,
        sleep_split_min_lull_seconds=_SLEEP_SPLIT_MIN_LULL_SECONDS,
    )


def _resolve_web_source_checkpoint(
    conversation_id: str,
    source_message_id: str,
) -> int | None:
    db_path = _resolve_whatsapp_web_source_config()
    _, hermes_home_path, _, _ = _resolve_cross_source_paths()
    return _conversation_sources.whatsapp_web_source_message_rowid(
        conversation_id,
        source_message_id,
        hermes_home=hermes_home_path,
        web_source_db_path=db_path,
    )


def _make_memorize_run_context() -> _memorize_endpoint.MemorizeRunContext:
    return _memorize_endpoint.MemorizeRunContext(
        base=_make_memorize_context(),
        load_turn_state_and_soul_card=_load_turn_state_and_soul_card,
        normalize_text_list=_normalize_text_list,
        run_consolidation_task=_run_consolidation_task,
        clear_last_display_segments_for_nonparticipants=_clear_last_display_segments_for_nonparticipants,
        resolve_web_source_checkpoint=_resolve_web_source_checkpoint,
        memorize_targets_complete=_memorize_targets_complete,
        background_tasks_set=_BACKGROUND_TASKS,
    )


def _make_memorize_endpoint_context() -> _memorize_endpoint.MemorizeEndpointContext:
    return _memorize_endpoint.MemorizeEndpointContext(
        base=_make_memorize_context(),
        safe_payload=_safe_payload,
        get_service_from_payload=lambda safe: _get_service_from_payload(safe, operation="memorize"),
        extract_scope=_extract_scope,
        extract_conversation_id=_extract_conversation_id,
        normalize_conversation=_normalize_conversation,
        pick_str=_pick_str,
        sqlite_current_path=_sqlite_current_path,
        clear_cached_services=_clear_cached_services,
        consolidation_running=_CONSOLIDATION_RUNNING,
        get_storage_dir=_get_storage_dir,
        run_memorize_segments=_run_memorize_segments,
        run_consolidation_task=_run_consolidation_task,
        get_config=lambda: _CONFIG,
        prepare_frozen_payload=_prepare_frozen_memorize,
        image_finalize_pending=_mentra_routes.image_finalize_pending,
    )


async def _run_memorize_segments(
    *,
    memorize_segments: list[_memorize_endpoint.MemorizeSegment],
    svc: Any,
    scope: dict[str, Any],
    conversation_id: str | None,
    soul_id: str,
    uid: str,
    processed_cursor: int,
    safe: dict[str, Any],
    resource_url: str,
    chat_key: str | None,
    merged_len: int,
    force: bool,
    sleep_stats: Any,
    segments_dir: Path,
    zi: Any = None,
    cross_memorize: bool = False,
    final_cursors: dict[str, dict[str, Any]] | None = None,
    historical: bool = False,
    batch_owned: bool = False,
) -> bool:
    success = False
    try:
        success = await _memorize_endpoint.run_memorize_segments(
            memorize_segments=memorize_segments,
            svc=svc,
            scope=scope,
            conversation_id=conversation_id,
            soul_id=soul_id,
            uid=uid,
            processed_cursor=processed_cursor,
            safe=safe,
            resource_url=resource_url,
            chat_key=chat_key,
            merged_len=merged_len,
            force=force,
            sleep_stats=sleep_stats,
            run_ctx=_make_memorize_run_context(),
            segments_dir=segments_dir,
            zi=zi,
            cross_memorize=cross_memorize,
            final_cursors=final_cursors,
            historical=historical,
        )
        return success
    finally:
        if not batch_owned:
            await _finish_memorize_claim(_memorize_lock_key(uid, soul_id), success)


# ---- Memorize endpoint ----

def _public_model_operation(payload: dict[str, Any], operation: str, cid: str | None = None) -> str | None:
    if _message_log.derive_source_label(cid or _extract_conversation_id(payload)) != "sillytavern" and any(
        key in payload for key in ("llm_profiles", "claude_code")
    ):
        return None
    return operation


def _sillytavern_source_deleted(cid: str, uid: str, sid: str) -> bool:
    return _message_log.derive_source_label(cid) == "sillytavern" and _conversation_sources.sillytavern_source_deleted(
        storage_dir=_get_storage_dir(_CONFIG), user_id=uid, soul_id=sid, conversation_id=cid,
    )


@app.delete("/conversation/{conversation_id}/source", operation_id="retire_conversation_source")
async def retire_conversation_source(conversation_id: str, payload: dict[str, Any] = Body(...)):
    cid = _canonical_conversation_id(conversation_id)
    scope = _extract_scope(_safe_payload(payload)) or {}
    uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not uid or not sid or not cid or _message_log.derive_source_label(cid) != "sillytavern":
        raise HTTPException(status_code=400, detail="ST source retirement requires a chat and Soul scope")
    db_path = _sqlite_current_path(uid, sid)
    if db_path is None or not db_path.exists():
        raise HTTPException(status_code=404, detail="Soul does not exist")
    async with _get_memorize_lock(_memorize_lock_key(uid, sid)):
        con = _sqlite_connect(db_path, mode="rw")
        try:
            con.row_factory = sqlite3.Row
            _sqlite_ensure_conversation_state_schema(con)
            con.execute("BEGIN IMMEDIATE")
            row = _conversation_state_row(con, cid, user_id=uid, soul_id=sid)
            _conversation_sources.retire_sillytavern_source(
                storage_dir=_get_storage_dir(_CONFIG), user_id=uid, soul_id=sid, conversation_id=cid,
            )
            if row is not None:
                _write_conversation_state(cid, user_id=uid, soul_id=sid, connection=con, updates={
                    "rolling_summary": None, "rolling_summary_cursor_id": None,
                    "rolling_summary_cursor_source_message_id": None, "rolling_summary_cursor_ts": None,
                    "rolling_summary_updated_at": datetime.now(UTC).isoformat(),
                })
            con.commit()
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=f"ST source retirement failed: {exc}") from exc
        finally:
            con.close()
    return {"ok": True, "status": "retired"}


@app.post("/memorize", operation_id="memorize")
async def memorize(payload: dict[str, Any], background_tasks: BackgroundTasks, force: bool = False, tail: bool = False, rebuild: bool = False):
    intent = payload.get("intent")
    if intent is not None or "source_message_count" in payload:
        if intent not in {"manual", "automatic", "publish_only"}:
            raise HTTPException(status_code=400, detail="Invalid saved-source intent")
        safe = _safe_payload(payload)
        scope = _extract_scope(safe) or {}
        uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
        cid = _canonical_conversation_id(_extract_conversation_id(safe))
        if not uid or not sid or _message_log.derive_source_label(cid) != "sillytavern":
            raise HTTPException(status_code=400, detail="Saved ST publication requires a valid chat and Soul scope")
        count, rows = safe.get("source_message_count"), safe.get("conversation")
        if type(count) is not int or count < 0 or not isinstance(rows, list):
            raise HTTPException(status_code=400, detail="Invalid saved ST source")
        previous = -1
        for row in rows:
            index = row.get("source_conversation_index") if isinstance(row, dict) else None
            if type(index) is not int or not previous < index < count:
                raise HTTPException(status_code=400, detail="Saved ST positions must be ordered and within the source")
            previous = index
        db_path = _sqlite_current_path(uid, sid)
        if db_path is None or not db_path.exists():
            raise HTTPException(status_code=404, detail="Soul does not exist")
        async with _get_memorize_lock(_memorize_lock_key(uid, sid)):
            if _sillytavern_source_deleted(cid, uid, sid):
                raise HTTPException(status_code=409, detail="ST source has been deleted")
            _conversation_sources.persist_sillytavern_history_snapshot(
                storage_dir=_get_storage_dir(_CONFIG), user_id=uid, soul_id=sid,
                conversation_id=cid, history=rows, chat_name=_pick_str(safe, "chat_name"),
                source_message_count=count,
            )
            state, _, _ = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=sid)
            if not state.get("import_state"):
                end = count - 1
                updates = {}
                if _effective_digest_cursor_from_row(state) > end:
                    updates["digest_cursor"] = end
                if state.get("rolling_summary_cursor_id") is not None and state["rolling_summary_cursor_id"] > end:
                    updates["rolling_summary_cursor_id"] = end
                if updates:
                    _write_conversation_state(cid, user_id=uid, soul_id=sid, updates=updates)
                marker = _memorize_lock_key(uid, sid)
                active = _MEMORIZE_PROGRESS.get(marker, {}).get("_st_cursor_ceiling", {})
                waiting = _FORCED_MEMORIZE_RECHECK.get(marker, {})
                for bounds in (active, waiting.get("payload", {}).get("_st_cursor_ceiling", {})):
                    if cid in bounds:
                        bounds[cid]["ceiling"] = min(bounds[cid]["ceiling"], end)
            if intent == "publish_only":
                return {"ok": True, "status": "published"}
            if intent == "automatic":
                _tokens, capture = _prepare_auto_memorize(cid, uid, sid, safe, state, rows, dry_run=False)
                if capture is None:
                    imported = _soul_import_state(uid, sid)[1]
                    return {"ok": True, "status": "waiting_for_import" if imported.get("ordinary_waiting") else "deferred"}
                result = _schedule_auto_memorize(capture, _auto_memorize_scope(cid, uid, sid, safe, rows))
                return {"ok": True, "status": "accepted" if result == "launched" else "coalesced"}
        return await _memorize_owned(safe, background_tasks, force, tail=tail, rebuild=rebuild)
    return await _memorize_owned(payload, background_tasks, force, tail=tail, rebuild=rebuild,
                                 operation=_public_model_operation(payload, "memorize"))


async def _memorize_admitted(payload: dict[str, Any], background_tasks: BackgroundTasks, force: bool):
    return await _memorize_owned(payload, background_tasks, force, admitted=True)


async def _memorize_owned(payload: dict[str, Any], background_tasks: BackgroundTasks, force: bool,
                          *, tail: bool = False, rebuild: bool = False, admitted: bool = False, retry: bool = False,
                          historical: bool = False, batch_owned: bool = False, import_handoff: bool = False,
                          operation: str | None = "memorize"):
    safe = _safe_payload(payload) if admitted else deepcopy(_safe_payload(payload))
    if not _extract_conversation_id(safe):
        raise HTTPException(status_code=400, detail="conversation_id is required")
    scope = _extract_scope(safe) or {}
    uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not uid or not sid:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    safe["user"] = {**(safe.get("user") or {}), "user_id": uid, "soul_id": sid}
    marker = _memorize_lock_key(uid, sid)
    source = _message_log.derive_source_label(_extract_conversation_id(safe))
    if source not in {"whatsapp:dm", "whatsapp:group", "sillytavern", "atomic", "mentra", "replika", "import", "activity"}:
        if admitted and not batch_owned:
            await _finish_memorize_claim(marker, False)
        raise HTTPException(status_code=400, detail="Memorize requires a saved chat source with a supported history reader")
    if not retry and not admitted:
        _require_soul_active(uid, sid, import_handoff=import_handoff)
    if not admitted:
        with _STATE_LOCK:
            if (uid, sid) in _CONSOLIDATION_RUNNING:
                raise HTTPException(status_code=409, detail="cannot rebuild during consolidation" if rebuild else "Cannot Memorize during consolidation")
            import_cid, imported = _soul_import_state(uid, sid)
            if not historical and imported and (imported["stage"] != "complete" or _FORCED_MEMORIZE_INFLIGHT.get(marker) is True):
                if rebuild:
                    raise HTTPException(status_code=409, detail="Finish the import before rebuilding the Soul")
                if retry:
                    raise HTTPException(status_code=409, detail="Finish the import in Echo before retrying Memorize")
                _write_conversation_state(import_cid, user_id=uid, soul_id=sid,
                    updates={"import_ordinary_waiting": _extract_conversation_id(safe)})
                return JSONResponse(status_code=202, content={"status": "waiting_for_import"})
            if marker in _FORCED_MEMORIZE_INFLIGHT:
                raise HTTPException(status_code=409, detail="Memorize is already running")
            _FORCED_MEMORIZE_INFLIGHT[marker] = historical
    response = None
    try:
        if retry and not historical:
            failure = _paid_work_state(uid, sid).get("memorize_failure")
            if not failure:
                raise HTTPException(status_code=409, detail="No failed Memorize is ready to retry")
            _write_retry_memorize_state(
                _extract_conversation_id(safe), user_id=uid, soul_id=sid,
                updates={"memorize_failure": {**failure, "paused": True}},
            )
        if not retry and not historical:
            failure = _paid_work_state(uid, sid).get("memorize_failure")
            if failure:
                _write_conversation_state(
                    failure["conversation_id"], user_id=uid, soul_id=sid,
                    updates={"memorize_failure": {**failure, "paused": True}},
                )
            _require_soul_active(uid, sid, import_handoff=import_handoff)
        endpoint_ctx = _make_memorize_endpoint_context()
        if operation is None:
            endpoint_ctx = replace(endpoint_ctx, get_service_from_payload=_get_service_from_payload)
        if batch_owned:
            endpoint_ctx = replace(endpoint_ctx, run_memorize_segments=partial(_run_memorize_segments, batch_owned=True))
        if not historical:
            if safe.get("intent") == "manual" and not rebuild and not safe.get("_cross_memorize"):
                state, _, _ = _load_turn_state_and_soul_card(_extract_conversation_id(safe), user_id=uid, soul_id=sid)
                history = _normalize_conversation(safe.get("conversation") or [])
                for index, row in enumerate(history):
                    row.setdefault("source_conversation_index", index)
                producing = safe.get("memorize_chat", state.get("memorize_chat", True)) is not False
                if producing:
                    cursor, floor, web_source = _effective_digest_cursor_from_row(state), None, False
                else:
                    cursor, floor, web_source = _cross_history._resolve_background_cursor(_extract_conversation_id(safe), state)
                history = _conversation_sources.slice_tail_with_floor(history, since_cursor=cursor, recent_fallback_messages=0)
                if floor is not None:
                    history = [row for row in history if (_message_ts_ms(row) or 0) >= floor * 1000]
                cross = _build_cross_conversation_payload(_extract_conversation_id(safe), uid, sid, safe, history, cursor,
                                                        producing, strict_sources=True, trigger_web_source=web_source)
                if cross is not None:
                    safe = cross
                else:
                    _check_memorize_failure_targets(uid, sid)
                    response = JSONResponse(content={"ok": True, "status": "nothing_to_memorize"})
                    return response
            _register_memorize_bounds(safe, marker)
        response = await _memorize_endpoint.memorize_endpoint(
            safe, background_tasks, force, tail=tail, rebuild=rebuild,
            endpoint_ctx=endpoint_ctx,
            historical=historical,
        )
        return response
    finally:
        if not batch_owned and not any(task.func is _run_memorize_segments or
                                      (task.func is _run_consolidation_task and task.kwargs.get("release_memorize_claim"))
                                      for task in background_tasks.tasks):
            await _finish_memorize_claim(marker, response is not None and response.status_code < 400)


def _memorize_targets_complete(user_id: str, soul_id: str, targets: dict[str, Any]) -> bool:
    if not targets:
        return False
    con = _sqlite_connect(_sqlite_current_path(user_id, soul_id))
    try:
        con.row_factory = sqlite3.Row
        _sqlite_ensure_conversation_state_schema(con)
        for cid, target in targets.items():
            if target.get("memory_producing") is False:
                continue
            row = _conversation_state_row(con, cid, user_id=user_id, soul_id=soul_id)
            if row is None:
                continue
            if _sillytavern_source_deleted(cid, user_id, soul_id):
                continue
            prefix = "digest" if target.get("memory_producing", True) else "rolling_summary"
            cursor_field = "digest_cursor" if prefix == "digest" else "rolling_summary_cursor_id"
            current = (_effective_digest_cursor_from_row(dict(row))
                       if prefix == "digest" else row[cursor_field])
            expected = target.get("cursor")
            source_id = target.get("source_message_id")
            if _message_log.derive_source_label(cid).startswith("whatsapp:"):
                try:
                    _, hermes, sessions, channels = _resolve_cross_source_paths()
                    current, floor, _ = _resolve_source_cursor(
                        cid, current, row[f"{prefix}_cursor_source_message_id"],
                        row[f"{prefix}_cursor_ts"], rolling=False, hermes_home_path=hermes)
                    if source_id:
                        expected = _resolve_web_source_checkpoint(cid, source_id)
                    if expected is not None and current is not None and int(current) >= int(expected):
                        continue
                    pending = _load_tail_for_source_conversation(
                        conversation_id=cid, user_id=user_id, soul_id=soul_id,
                        since_cursor=current, recent_fallback_messages=0,
                        storage_dir=_get_storage_dir(_CONFIG), hermes_home_path=hermes,
                        sessions_index_path=sessions, state_db_path=channels, min_timestamp=floor)
                except Exception as exc:
                    if not _cross_history._whatsapp_source_unavailable(cid, exc):
                        raise
                    logger.error("WhatsApp source read failed for %s; skipping unsaved target %s: %s",
                                 cid, target, exc, exc_info=True)
                    continue
                if any((int(msg["source_conversation_index"]) <= int(expected) if expected is not None
                        else target.get("ts") is None or int(msg["ts_ms"]) // 1000 <= int(target["ts"]))
                       for msg in pending):
                    return False
                logger.warning("Skipping WhatsApp unsaved target %s for %s: no eligible pending history", target, cid)
                continue
            if (_message_log.derive_source_label(cid) == "sillytavern" and expected is not None
                    and current is not None and int(current) < int(expected)):
                _, snapshot = _conversation_sources._read_sillytavern_snapshot(
                    storage_dir=_get_storage_dir(_CONFIG), user_id=user_id, soul_id=soul_id,
                    conversation_id=cid)
                count = (snapshot or {}).get("source_message_count")
                if type(count) is int and int(expected) >= count:
                    remaining = _conversation_sources.load_sillytavern_tail(
                        storage_dir=_get_storage_dir(_CONFIG), user_id=user_id, soul_id=soul_id,
                        conversation_id=cid, since_cursor=int(current), recent_fallback_messages=0)
                    if not remaining:
                        continue
            if source_id:
                expected = _resolve_web_source_checkpoint(cid, source_id)
                current_id = row[f"{prefix}_cursor_source_message_id"]
                current = _resolve_web_source_checkpoint(cid, current_id) if current_id else None
            if expected is None or current is None or int(current) < int(expected):
                return False
        return True
    finally:
        con.close()


def _check_memorize_failure_targets(uid: str, sid: str) -> None:
    failure = _paid_work_state(uid, sid).get("memorize_failure")
    if failure and failure.get("targets") and not _memorize_targets_complete(uid, sid, failure["targets"]):
        raise HTTPException(status_code=409, detail="Saved source has not completed failed Memorize targets; Retry is still required")


def _register_memorize_bounds(safe: dict[str, Any], marker: str, *, register: bool = True) -> None:
    if "_st_cursor_ceiling" not in safe:
        scope = _extract_scope(safe) or {}
        uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
        checkpoints = safe.get("_final_cursors") or {}
        if not checkpoints:
            cid = _extract_conversation_id(safe)
            end = safe.get("source_message_count")
            if type(end) is int:
                checkpoints = {cid: {"cursor": end - 1}}
        bounds = {}
        for cid, checkpoint in checkpoints.items():
            if _message_log.derive_source_label(cid) != "sillytavern":
                continue
            path = _conversation_sources._chat_snapshot_path(storage_dir=_get_storage_dir(_CONFIG),
                user_id=uid, soul_id=sid, conversation_id=cid, source_label="sillytavern")
            snapshot = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            count = snapshot.get("source_message_count")
            end = count - 1 if type(count) is int else int(checkpoint["cursor"])
            bounds[cid] = {"end": end, "ceiling": end}
        safe["_st_cursor_ceiling"] = bounds
    if register:
        _MEMORIZE_PROGRESS.setdefault(marker, {})["_st_cursor_ceiling"] = safe["_st_cursor_ceiling"]


def _prepare_frozen_memorize(safe: dict[str, Any], uid: str, sid: str) -> bool:
    """Subtract fresh checkpoints without refreshing the captured conversation."""
    grouped = {}
    for row in safe.get("conversation") or []:
        cid = str(row.get("source_conversation_id") or _extract_conversation_id(safe))
        grouped.setdefault(cid, []).append(row)
    retained, final = [], {}
    _, hermes_home, _, _ = _resolve_cross_source_paths()
    for cid, rows in grouped.items():
        producing = (safe.get("_final_cursors", {}).get(cid) or {}).get("memory_producing", True)
        if not producing:
            retained.extend(rows)
            checkpoint = (safe.get("_final_cursors") or {}).get(cid)
            if checkpoint:
                final[cid] = checkpoint
            continue
        state, _, _ = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=sid)
        cursor = _effective_digest_cursor_from_row(state)
        try:
            cursor, floor, web = _resolve_source_cursor(cid, cursor, state.get("digest_cursor_source_message_id"),
                state.get("digest_cursor_ts"), rolling=False, hermes_home_path=hermes_home)
            if web:
                available = []
                for row in rows:
                    if int(row.get("source_conversation_index", 0)) >= 0:
                        source_id = str(row.get("source_message_id") or "")
                        index = _resolve_web_source_checkpoint(cid, source_id)
                        if index is None:
                            logger.warning("Skipping unavailable captured WhatsApp message %s for %s", source_id, cid)
                            continue
                        row["source_conversation_index"] = index
                    available.append(row)
                rows = available
        except Exception as exc:
            if not _cross_history._whatsapp_source_unavailable(cid, exc):
                raise
            logger.error("Captured WhatsApp source read failed for %s; skipping: %s", cid, exc, exc_info=True)
            continue
        if state.get("import_state") and not cid.startswith("import:dm:"):
            cursor = max(cursor, state["import_state"]["history_end_index"] - 1)
        context = [row for row in rows if int(row.get("source_conversation_index", 0)) < 0]
        processing = [row for row in rows if int(row.get("source_conversation_index", 0)) >= 0]
        tail = _conversation_sources.slice_tail_with_floor(processing, since_cursor=cursor, recent_fallback_messages=0)
        if floor is not None:
            tail = [row for row in tail if int(row.get("ts_ms") or 0) >= floor * 1000]
        checkpoint = _source_cursor_checkpoint(tail, web_source=web)
        if checkpoint:
            final[cid] = {**checkpoint, "memory_producing": producing}
            retained.extend(context + tail)
    retained.sort(key=_cross_history.message_sort_key)
    safe["conversation"] = retained
    safe["_final_cursors"] = final
    eligible = any(value["memory_producing"] for value in final.values())
    if eligible and safe.get("_automatic_memorize"):
        cid = _extract_conversation_id(safe)
        trigger = [row for row in retained if row.get("source_conversation_id") == cid and row.get("memorize_chat") is not False]
        if not trigger and _message_log.derive_source_label(cid).startswith("whatsapp:"):
            trigger = [row for row in retained if row.get("memorize_chat") is not False]
        eligible = (_estimate_primary_memorize_tokens(retained) >= _MIN_CHUNK_TOKENS
                    and (_sillytavern_source_deleted(cid, uid, sid)
                         or _unmemorized_sleep_gap_detected(trigger, -1, safe, min_chunk_tokens=0)))
    if not eligible:
        _check_memorize_failure_targets(uid, sid)
    return eligible


def _retry_memorize_anchor(cid: str, user_id: str, soul_id: str) -> str | None:
    con = _sqlite_connect(_sqlite_current_path(user_id, soul_id))
    try:
        row = con.execute(
            "SELECT conversation_id FROM conversations WHERE user_id = ? AND soul_id = ? "
            "ORDER BY conversation_id = ? DESC, conversation_id LIMIT 1",
            (user_id, soul_id, cid),
        ).fetchone()
        return row[0] if row else None
    finally:
        con.close()


def _write_retry_memorize_state(cid: str | None, *, user_id: str, soul_id: str,
                               updates: dict[str, Any], connection: Any = None) -> None:
    if cid is not None:
        _write_conversation_state(cid, user_id=user_id, soul_id=soul_id, updates=updates, connection=connection)
        return
    # Recovery still owns saved work when every conversation has been deleted.
    con = connection or _sqlite_connect(_sqlite_current_path(user_id, soul_id))
    try:
        con.row_factory = sqlite3.Row
        if connection is None:
            con.execute("BEGIN IMMEDIATE")
        patch = {"finish": updates.get("finish_segment_work", False)}
        if "memorize_failure" in updates:
            patch["replacement"] = updates["memorize_failure"]
        if "memorize_segment_work" in updates:
            patch["segment_work"] = updates["memorize_segment_work"]
        _soul_state.write(con, {"memorize_failure": _patch_memorize_failure(
            con, **patch, resolve_source_checkpoint=_resolve_web_source_checkpoint)})
        if connection is None:
            con.commit()
    finally:
        if connection is None:
            con.close()


@app.post("/memorize/retry", operation_id="retry_memorize")
async def retry_memorize(user_id: str, soul_id: str, background_tasks: BackgroundTasks):
    scope = _extract_scope(_safe_payload({"user": {"user_id": user_id, "soul_id": soul_id}})) or {}
    user_id, soul_id = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not user_id or not soul_id:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    import_cid, imported = _soul_import_state(user_id, soul_id)
    failure = _paid_work_state(user_id, soul_id).get("memorize_failure")
    if imported.get("ordinary_waiting"):
        if imported["stage"] != "complete" or imported.get("error"):
            raise HTTPException(status_code=409, detail="Finish the import in Echo before retrying Memorize")
        if _soul_state.consolidation_failure(_paid_work_state(user_id, soul_id)) and not (failure or {}).get("segment_work"):
            raise HTTPException(status_code=409, detail="Retry consolidation before the waiting Memorize")
        with _STATE_LOCK:
            if _memorize_lock_key(user_id, soul_id) in _FORCED_MEMORIZE_INFLIGHT:
                raise HTTPException(status_code=409, detail="Memorize is already running")
            if failure:
                _write_retry_memorize_state(_retry_memorize_anchor(failure["conversation_id"], user_id, soul_id),
                                          user_id=user_id, soul_id=soul_id,
                                          updates={"memorize_failure": {"paused": True}})
            _FORCED_MEMORIZE_INFLIGHT[_memorize_lock_key(user_id, soul_id)] = False
        background_tasks.add_task(_import_routes.run_waiting_memorize, sys.modules[__name__],
                                  scoped={"user_id": user_id, "soul_id": soul_id}, import_cid=import_cid, retry=True)
        return {"ok": True, "status": "accepted"}
    if not failure:
        raise HTTPException(status_code=409, detail="No failed Memorize is ready to retry")
    marker = _memorize_lock_key(user_id, soul_id)
    if marker in _FORCED_MEMORIZE_INFLIGHT:
        raise HTTPException(status_code=409, detail="Memorize is already running")
    cid = _retry_memorize_anchor(failure["conversation_id"], user_id, soul_id)
    if failure.get("segment_work"):
        with _STATE_LOCK:
            _cid, current_import = _soul_import_state(user_id, soul_id)
            if current_import and current_import["stage"] != "complete":
                raise HTTPException(status_code=409, detail="Finish the import in Echo before retrying Memorize")
            if marker in _FORCED_MEMORIZE_INFLIGHT:
                raise HTTPException(status_code=409, detail="Memorize is already running")
            _write_retry_memorize_state(cid, user_id=user_id, soul_id=soul_id,
                                      updates={"memorize_failure": {"paused": True}})
            _FORCED_MEMORIZE_INFLIGHT[marker] = False
        background_tasks.add_task(_import_routes.run_waiting_memorize, sys.modules[__name__],
                                  scoped={"user_id": user_id, "soul_id": soul_id}, retry=True)
        return {"ok": True, "status": "accepted"}
    complete = _memorize_targets_complete(user_id, soul_id, failure["targets"])
    payload = None
    if cid is not None and not (cid == failure["conversation_id"] and complete):
        payload = _saved_memorize_payload(cid, user_id, soul_id, failure)
    if payload is None:
        if failure["targets"] and not complete:
            _check_memorize_failure_targets(user_id, soul_id)
        svc = None
        if cid is not None:
            if (user_id, soul_id) in _CONSOLIDATION_RUNNING:
                raise HTTPException(status_code=409, detail="consolidation already in progress")
            svc = _get_service_from_payload(
                {"user": {"user_id": user_id, "soul_id": soul_id}}, operation="consolidation"
            )
        handoff_failure = failure if cid is not None and not _soul_state.consolidation_failure(
            _paid_work_state(user_id, soul_id)
        ) else None
        if handoff_failure is None:
            _write_retry_memorize_state(cid, user_id=user_id, soul_id=soul_id, updates={"memorize_failure": None})
        if cid is not None:
            _FORCED_MEMORIZE_INFLIGHT[marker] = False
            background_tasks.add_task(
                _run_consolidation_task, svc,
                conversation_id=cid, soul_id=soul_id, uid=user_id,
                progress_key=marker, memorize_progress=_MEMORIZE_PROGRESS, release_memorize_claim=True,
                completed_memorize_failure=handoff_failure,
            )
        return {"ok": True, "status": "already_memorized"}
    return await _memorize_owned(payload, background_tasks, True, retry=True)


def _saved_memorize_payload(cid: str, user_id: str, soul_id: str, failure: dict | None = None) -> dict | None:
    state, _, _ = _load_turn_state_and_soul_card(cid, user_id=user_id, soul_id=soul_id)
    storage, hermes, sessions, channels = _resolve_cross_source_paths()
    filing_policy = {
        **{target_cid: target.get("memory_producing", True)
           for target_cid, target in (failure or {}).get("targets", {}).items()},
        **((failure or {}).get("filing_policy") or {}),
    }
    memory_producing = _cross_history._source_memorize_policy(cid, state, filing_policy)
    if memory_producing is not None:
        filing_policy[cid] = memory_producing
    saved_cursor = _effective_digest_cursor_from_row(state)
    web_source = _message_log.derive_source_label(cid).startswith("whatsapp:")
    try:
        if memory_producing is None:
            history = []
        elif memory_producing:
            cursor, floor, web_source = _resolve_source_cursor(
                cid, saved_cursor, state.get("digest_cursor_source_message_id"),
                state.get("digest_cursor_ts"), rolling=False, hermes_home_path=hermes,
            )
        else:
            cursor, floor, web_source = _cross_history._resolve_background_cursor(cid, state)
            saved_cursor = cursor
        if memory_producing is not None:
            history = _load_tail_for_source_conversation(
                conversation_id=cid, user_id=user_id, soul_id=soul_id, since_cursor=cursor,
                recent_fallback_messages=0, storage_dir=storage, hermes_home_path=hermes,
                sessions_index_path=sessions, state_db_path=channels, min_timestamp=floor,
                import_state=state.get("import_state"),
            )
    except Exception as exc:
        if not _cross_history._whatsapp_source_unavailable(cid, exc):
            raise
        logger.error("Retry WhatsApp source read failed for %s; skipping: %s", cid, exc, exc_info=True)
        history = []
    payload = _build_cross_conversation_payload(
        cid, user_id, soul_id, {"memorize_chat": memory_producing}, history,
        saved_cursor, bool(memory_producing),
        trigger_web_source=web_source,
        strict_sources=True,
        filing_policy=filing_policy,
    )
    # Background context alone has no extraction to retry; use the existing close-out path.
    return payload if payload and any(
        target.get("memory_producing", True) for target in payload["_final_cursors"].values()
    ) else None


@app.get("/memorize/progress", operation_id="memorize_progress")
async def memorize_progress(user_id: str = "", soul_id: str = ""):
    return _memorize_endpoint.memorize_progress_endpoint(
        user_id,
        soul_id,
        memorize_lock_key=_memorize_lock_key,
        memorize_progress=_MEMORIZE_PROGRESS,
    )


@app.post("/memorize/cancel", operation_id="memorize_cancel")
async def memorize_cancel(payload: dict[str, Any] = Body(...)):
    return _memorize_endpoint.memorize_cancel_endpoint(
        payload,
        memorize_lock_key=_memorize_lock_key,
        memorize_progress=_MEMORIZE_PROGRESS,
        memorize_cancel=_MEMORIZE_CANCEL,
        memorize_inflight=_FORCED_MEMORIZE_INFLIGHT,
    )


# ---- Consolidation endpoint ----


def _consolidation_request_context(
    conversation_id: str,
    payload: dict[str, Any],
) -> tuple[str, dict[str, Any], str, str, Any]:
    cid = _canonical_conversation_id(conversation_id)
    if not cid:
        raise HTTPException(status_code=400, detail="conversation_id is required")
    safe = _safe_payload(payload)
    scope = _extract_scope(safe)
    uid = str(scope.get("user_id") or "").strip()
    soul_id = str(scope.get("soul_id") or "").strip()
    if not uid or not soul_id:
        raise HTTPException(status_code=400, detail="user_id and soul_id required")
    if _memorize_lock_key(uid, soul_id) in _FORCED_MEMORIZE_INFLIGHT:
        raise HTTPException(status_code=409, detail="Memory work is running")
    db_path = _sqlite_current_path(uid, soul_id)
    if db_path is None or not db_path.exists():
        raise HTTPException(status_code=404, detail="conversation database not found")
    con = _sqlite_connect(db_path, mode="ro")
    try:
        con.row_factory = sqlite3.Row
        if _conversation_state_row(con, cid, user_id=uid, soul_id=soul_id) is None:
            raise HTTPException(status_code=404, detail="conversation state not found")
    finally:
        con.close()
    safe["user"] = {"user_id": uid, "soul_id": soul_id, "conversation_id": cid}
    safe["conversation_id"] = cid
    return cid, safe, uid, soul_id, _get_service_from_payload(
        safe, operation=_public_model_operation(safe, "consolidation", cid)
    )


@app.post("/conversation/{conversation_id}/consolidation/force", operation_id="force_consolidation")
async def force_consolidation(
    conversation_id: str,
    payload: dict[str, Any] = Body(...),
):
    try:
        cid, safe, uid, soul_id, svc = _consolidation_request_context(
            conversation_id, payload
        )
        _require_soul_active(uid, soul_id)
        state_lock = _get_memorize_lock(_memorize_lock_key(uid, soul_id))
        out = await _run_consolidation_pipeline_once(
            svc=svc,
            deps=_make_consolidation_deps(),
            state_lock=state_lock,
            running=_CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=_load_cross_tail_for_ai,
            format_all_chat_history_for_ai=_format_all_chat_history_for_ai,
            conversation_id=cid,
            soul_id=soul_id,
            user_id=uid,
            force=True,
        )
        if out.get("status") == "skipped":
            reason = str(out.get("reason") or "")
            if reason == "in_progress":
                raise HTTPException(status_code=409, detail="consolidation already in progress")
            return {"ok": True, "status": "skipped", "reason": reason}
        result = out.get("result") or {}

        _record_call(
            "consolidation.force",
            safe,
            ok=True,
            info={
                "conversationId": cid,
            },
        )
        return {"ok": True, "status": "completed", "result": result}
    except HTTPException as exc:
        _record_call(
            "consolidation.force", payload, ok=False, error="HTTPException"
        )
        raise
    except Exception as exc:
        logger.exception("consolidation.force failed: %s", exc)
        _record_call(
            "consolidation.force",
            payload,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise HTTPException(status_code=500, detail="Internal Server Error. Check server logs.") from exc


@app.post(
    "/conversation/{conversation_id}/consolidation/retry",
    operation_id="retry_consolidation",
)
async def retry_consolidation(
    conversation_id: str,
    payload: dict[str, Any] = Body(...),
):
    cid, _safe, uid, soul_id, svc = _consolidation_request_context(
        conversation_id, payload
    )
    if (uid, soul_id) in _CONSOLIDATION_RUNNING:
        raise HTTPException(status_code=409, detail="consolidation already in progress")
    state, _card, db_path = _load_turn_state_and_soul_card(
        cid, user_id=uid, soul_id=soul_id
    )
    if db_path is None or not db_path.exists():
        raise HTTPException(status_code=404, detail="conversation database not found")
    if _active_consolidation_failure(state)[0] is None:
        raise HTTPException(status_code=409, detail="no failed consolidation to retry")
    _FORCED_MEMORIZE_INFLIGHT[_memorize_lock_key(uid, soul_id)] = False
    task = asyncio.create_task(
        _run_consolidation_task(
            svc,
            conversation_id=cid,
            soul_id=soul_id,
            uid=uid,
            force=True,
            release_memorize_claim=True,
        )
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return JSONResponse(
        status_code=202,
        content={"ok": True, "status": "accepted", "conversation_id": cid},
    )


# ---- Categories endpoints ----

@app.get("/categories", operation_id="list_memory_categories")
async def list_memory_categories(user_id: str = "", soul_id: str = "", include_empty: bool = False):
    return await _crud_endpoints.list_memory_categories_endpoint(
        user_id=user_id,
        soul_id=soul_id,
        include_empty=include_empty,
        config=_CONFIG,
        default_llm_profiles_from_server_config=_default_llm_profiles_from_server_config,
        get_service_from_payload=_get_service_from_payload,
        has_category_content=_has_category_content,
    )


@app.post("/categories/search", operation_id="search_memory_categories")
async def search_memory_categories(payload: dict[str, Any]):
    """Payload-driven category listing (matches SillyTavern plugin's local mode)."""
    return await _crud_endpoints.search_memory_categories_endpoint(
        payload,
        safe_payload=_safe_payload,
        get_service_from_payload=_get_service_from_payload,
        extract_scope=_extract_scope,
        canonicalize_scope_where=_canonicalize_scope_where,
        has_category_content=_has_category_content,
        record_call=_record_call,
    )


@app.get("/souls/{soul_id}/relationships", operation_id="list_relationships")
async def list_relationships(
    soul_id: str,
    user_id: str,
):
    return await _crud_endpoints.list_relationships_endpoint(
        soul_id=soul_id,
        user_id=user_id,
        sqlite_current_path=_sqlite_current_path,
        json_from_db=_json_from_db,
    )


@app.post("/souls/{soul_id}/relationships", operation_id="create_relationship")
async def create_relationship(
    soul_id: str,
    payload: dict[str, Any] = Body(...),
):
    return await _crud_endpoints.create_relationship_endpoint(
        soul_id=soul_id,
        payload=payload,
        get_service_from_payload=_get_service_from_payload,
        json_from_db=_json_from_db,
    )


@app.patch("/souls/{soul_id}/relationships/{speaker_id}", operation_id="update_relationship")
async def update_relationship(
    soul_id: str,
    speaker_id: str,
    payload: dict[str, Any] = Body(...),
):
    return await _crud_endpoints.update_relationship_endpoint(
        soul_id=soul_id,
        speaker_id=speaker_id,
        payload=payload,
        get_service_from_payload=_get_service_from_payload,
        json_from_db=_json_from_db,
    )


@app.delete("/souls/{soul_id}/relationships/{speaker_id}", operation_id="delete_relationship")
async def delete_relationship(
    soul_id: str,
    speaker_id: str,
    user_id: str,
):
    return await _crud_endpoints.delete_relationship_endpoint(
        soul_id=soul_id,
        speaker_id=speaker_id,
        user_id=user_id,
        get_service_from_payload=_get_service_from_payload,
        json_from_db=_json_from_db,
    )


# ---- Narrative suggestion endpoint ----

@app.post("/souls/{soul_id}/narrative_suggestion", operation_id="narrative_suggestion")
async def narrative_suggestion(soul_id: str, payload: dict[str, Any] = Body(...)):
    _require_soul_active(str(payload.get("user_id") or ""), soul_id)
    return await _crud_endpoints.narrative_suggestion_endpoint(
        soul_id=soul_id,
        payload=payload,
        sqlite_current_path=_sqlite_current_path,
        sqlite_connect=_sqlite_connect,
        sqlite_ensure_conversation_state_schema=_sqlite_ensure_conversation_state_schema,
        sqlite_ensure_nonempty=_sqlite_ensure_nonempty,
        get_service_from_payload=lambda safe: _get_service_from_payload(safe, operation="st_reply"),
        build_retrieve_identity_context=_build_retrieve_identity_context,
        snapshot_previous_narrative_self=snapshot_previous_narrative_self,
        utility_max_tokens=None,
    )


# ---- Conversation state endpoints ----

@app.get("/conversation/{conversation_id}/state", operation_id="get_conversation_state")
async def get_conversation_state(
    conversation_id: str,
    soul_id: str | None = None,
    user_id: str | None = None,
):
    return await _crud_endpoints.get_conversation_state_endpoint(
        conversation_id=conversation_id,
        soul_id=soul_id,
        user_id=user_id,
        sqlite_current_path=_sqlite_current_path,
        sqlite_connect=_sqlite_connect,
        sqlite_ensure_conversation_state_schema=_sqlite_ensure_conversation_state_schema,
        conversation_state_from_row=_conversation_state_from_row,
        conversation_state_row=_conversation_state_row,
        get_service_from_payload=_get_service_from_payload,
    )


@app.patch("/conversation/{conversation_id}/state", operation_id="patch_conversation_state")
async def patch_conversation_state(
    conversation_id: str,
    payload: dict[str, Any] | None = Body(default=None),
    soul_id: str | None = None,
    user_id: str | None = None,
):
    return await _crud_endpoints.patch_conversation_state_endpoint(
        conversation_id=conversation_id,
        payload=payload,
        soul_id=soul_id,
        user_id=user_id,
        pick_str=_pick_str,
        write_conversation_state=_write_conversation_state,
    )


# ---- Clear memory endpoint ----

@app.post("/clear", operation_id="clear_memory")
async def clear_memory(payload: dict[str, Any]):
    return await _crud_endpoints.clear_memory_endpoint(
        payload,
        safe_payload=_safe_payload,
        extract_scope=_extract_scope,
        get_service_from_payload=_get_service_from_payload,
        record_call=_record_call,
    )


# ---- Retrieve & timeline endpoints ----

@app.post("/retrieve", operation_id="retrieve")
async def retrieve(payload: dict[str, Any]):
    try:
        out = await _run_retrieve(payload)
        _record_call(
            "retrieve",
            _safe_payload(payload),
            ok=True,
            info={
                "queries": out.get("queries"),
                "where": _extract_retrieve_where(_safe_payload(payload)),
                "method": out.get("method"),
                "conversationId": out.get("conversation_id"),
            },
        )
        return out
    except HTTPException as he:
        _record_call(
            "retrieve",
            payload,
            ok=False,
            error=str(getattr(he, "detail", he)),
        )
        raise
    except Exception as exc:
        _record_call(
            "retrieve",
            payload,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
        _raise_upstream_http_error(exc, op="retrieve")


@app.get("/timeline", operation_id="timeline")
async def timeline(
    entity: str,
    user_id: str,
    soul_id: str,
    as_of: str | None = None,
    limit: int = 200,
):
    entity_name = str(entity or "").strip()
    uid = str(user_id or "").strip()
    sid = str(soul_id or "").strip()
    if not entity_name:
        raise HTTPException(status_code=400, detail="entity is required")
    if not uid or not sid:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")

    as_of_dt = _parse_as_of_datetime(as_of)
    scope = {"user_id": uid, "soul_id": sid}
    safe = {"user": scope}
    svc = _get_service_from_payload(safe)

    entities = svc.database.entity_repo.list_all(where=scope)
    query_norm = "_".join(entity_name.lower().split())
    target = next(
        (
            e
            for e in entities
            if e.normalized == query_norm or e.name.lower() == entity_name.lower()
        ),
        None,
    )
    if target is None:
        return {
            "ok": True,
            "entity": {"name": entity_name, "id": None},
            "as_of": as_of_dt.isoformat() if as_of_dt is not None else None,
            "timeline": [],
            "count": 0,
        }

    outgoing = svc.database.triple_repo.get_edges_from(
        target.id, current_only=False, where=scope, as_of=as_of_dt
    )
    incoming = svc.database.triple_repo.get_edges_to(
        target.id, current_only=False, where=scope, as_of=as_of_dt
    )

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for edge in [*outgoing, *incoming]:
        edge_id = str(edge.id or "").strip()
        if edge_id and edge_id in seen:
            continue
        if edge_id:
            seen.add(edge_id)

        event: dict[str, Any] = {
            "edge_id": edge_id or None,
            "predicate": edge.predicate,
            "subject_id": edge.subject_id,
            "subject_kind": edge.subject_kind,
            "object_id": edge.object_id,
            "object_kind": edge.object_kind,
            "valid_from": edge.valid_from.isoformat() if isinstance(edge.valid_from, datetime) else None,
            "valid_to": edge.valid_to.isoformat() if isinstance(edge.valid_to, datetime) else None,
            "confidence": edge.confidence,
            "source_memory_id": edge.source_memory_id,
        }

        related_memory_id = None
        if edge.subject_kind == "memory":
            related_memory_id = edge.subject_id
        elif edge.object_kind == "memory":
            related_memory_id = edge.object_id
        elif isinstance(edge.source_memory_id, str) and edge.source_memory_id.strip():
            related_memory_id = edge.source_memory_id.strip()
        if related_memory_id:
            memory_item = svc.database.memory_item_repo.get_item(related_memory_id)
            if memory_item is not None:
                event["memory"] = {
                    "id": memory_item.id,
                    "memory_type": memory_item.memory_type,
                    "summary": memory_item.summary,
                    "happened_at": (
                        memory_item.happened_at.isoformat()
                        if isinstance(memory_item.happened_at, datetime)
                        else None
                    ),
                }

        rows.append(event)

    rows.sort(
        key=lambda row: (
            row.get("valid_from") or "",
            row.get("edge_id") or "",
        )
    )
    limit = max(1, min(int(limit or 200), 500))
    timeline_rows = rows[:limit]
    return {
        "ok": True,
        "entity": {
            "id": target.id,
            "name": target.name,
            "entity_type": target.entity_type,
        },
        "as_of": as_of_dt.isoformat() if as_of_dt is not None else None,
        "timeline": timeline_rows,
        "count": len(timeline_rows),
    }


_graph_routes.register_graph_routes(app, get_service=lambda payload: _get_service_from_payload(payload))


@app.post("/integration/atomic/memories", operation_id="atomic_create_memory", tags=["integration"])
async def atomic_create_memory(payload: AtomicManualMemoryRequest):
    scope = _atomic_memory_creation_scope(payload)
    svc = _get_service_from_payload({"user": scope})
    try:
        return await svc.graph_create_manual_memory(payload.text, where=scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _atomic_memory_creation_scope(payload: AtomicManualMemoryRequest) -> dict[str, str]:
    uid = payload.user_id.strip()
    sid = payload.soul_id.strip()
    if not uid or not sid:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    return {"user_id": uid, "soul_id": sid}


@app.post("/integration/atomic/memories/from-chat", operation_id="atomic_create_memory_from_chat", status_code=201, tags=["integration"])
async def atomic_create_memory_from_chat(payload: AtomicChatMemoryRequest):
    scope = _atomic_memory_creation_scope(payload)
    try:
        day = date.fromisoformat(payload.day) if payload.day is not None else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="day must be a valid YYYY-MM-DD date") from exc
    svc = _get_service_from_payload({"user": scope})
    try:
        return await svc.graph_create_chat_memory(
            payload.text, where=scope, memory_type=payload.memory_type,
            source_role=payload.source_role, day=day,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_entity_routes.register_entity_routes(app, get_service=lambda payload: _get_service_from_payload(payload))


_review_routes.register_review_routes(
    app,
    get_service=lambda payload: _get_service_from_payload(payload),
    sqlite_current_path=lambda uid, sid: _sqlite_current_path(uid, sid),
    sqlite_connect=lambda path: _sqlite_connect(path),
)

_import_routes.register_import_routes(app, runtime=sys.modules[__name__])
_atomic_chat.register_atomic_chat_routes(app, runtime=sys.modules[__name__])


@app.post("/conversation/{conversation_id}/retrieve", operation_id="conversation_retrieve")
async def conversation_retrieve(
    conversation_id: str,
    payload: dict[str, Any] = Body(...),
):
    cid = _canonical_conversation_id(conversation_id)
    if not cid:
        raise HTTPException(status_code=400, detail="conversation_id is required")
    try:
        safe = _safe_payload(payload)
        scope = _extract_retrieve_where(safe) or {}
        uid = str(scope.get("user_id") or "").strip()
        soul_id = str(scope.get("soul_id") or "").strip()
        build_atomic_snapshot = bool(safe.get("build_atomic_snapshot", False))
        if uid and soul_id:
            safe["user"] = {"user_id": uid, "soul_id": soul_id, "conversation_id": cid}
            safe["conversation_id"] = cid
        svc = _get_service_from_payload(safe, operation="retrieve") if uid and soul_id else None
        user_name = svc.user_config.user_name if svc is not None else None
        current_row = _label_owner_messages([{
            "role": "user" if cid.startswith(("whatsapp:", "chat:atomic-", "mentra:")) else "unknown",
            "name": _pick_str(safe, "user_name"), "source_owner_id": safe.get("source_owner_id"),
        }], user_id=uid, user_name=user_name, conversation_id=cid)[0]
        safe["user_name"] = current_row.get("name")
        safe["source_owner_id"] = current_row.get("source_owner_id")
        dossiers = svc.list_active_dossiers(scope) if svc is not None else []
        anchor_context = _render_anchor_context({row.anchor_role: row for row in dossiers if row.anchor_role})
        all_categories_summary = svc.build_dossier_index(scope, dossiers=dossiers) if svc is not None else ""
        message = _pick_str(safe, "message", "query") or ""
        self_turn_directive = _pick_str(safe, "self_turn_directive") or ""
        self_turn_label = _pick_str(safe, "self_turn_label") or ""
        retrieve_focus = self_turn_directive or message
        if build_atomic_snapshot and not retrieve_focus:
            retrieve_focus = (
                f"{user_name}: From your recent conversations above, choose a salient thread and "
                "retrieve memory background that would help you understand it."
            )
            if safe.get("queries") is None:
                safe["query"] = retrieve_focus
        display_current_user_text = message if build_atomic_snapshot else retrieve_focus
        current_whatsapp_active_since = _current_whatsapp_active_since_for_soul(cid, soul_id)
        is_live_turn = bool(safe.get("is_live_turn")) and _message_log.derive_source_label(cid).startswith("whatsapp:")
        history = _prepare_current_whatsapp_history(
            conversation_id=cid,
            soul_id=soul_id,
            raw_history=safe.get("history"),
            active_since=current_whatsapp_active_since,
            load_source_history=bool(safe.get("load_source_history")),
            external_message_id=safe.get("external_message_id"),
            is_live_turn=is_live_turn,
            op="conversation.retrieve",
            exclude_external_message=False,
        )
        history_without_external = _filter_external_message_from_history(
            history,
            safe.get("external_message_id"),
        )
        safe["history"] = history_without_external
        _stamp_assistant_display_name(history, soul_id)
        state_row: dict[str, Any] | None = None
        cross_tail: list[dict[str, Any]] = []
        background_context_rows: list[dict[str, Any]] = []
        if uid and soul_id and retrieve_focus.strip():
            state_row, _, _db_path = _load_turn_state_and_soul_card(
                cid,
                user_id=uid,
                soul_id=soul_id,
            )
            if _db_path is not None and _db_path.exists():
                _con = _sqlite_connect(_db_path)
                try:
                    _con.row_factory = sqlite3.Row
                    _sqlite_ensure_conversation_state_schema(_con)
                    cross_tail = _load_cross_tail_with_activities_from_sources(
                        _con,
                        user_id=uid,
                        soul_id=soul_id,
                        exclude_conversation_id=cid,
                    )
                    background_context_rows = list(
                        _read_background_rolling_summaries_from_conversations(_con).values()
                    )
                finally:
                    _con.close()

        if uid and soul_id:
            _require_soul_active(uid, soul_id)
        chat_label_for_prompt = _chat_label_for_prompt(safe)
        if _MENTRA_RECALL_ACTIVE.get():
            history_for_ai = history_without_external
        else:
            history_for_ai = _filter_external_message_from_history(
                _current_history_for_ai(cid, uid, soul_id, history, state_row, is_live_turn=is_live_turn),
                safe.get("external_message_id"),
            )
        cross_tail = _label_owner_messages(cross_tail, user_id=uid, user_name=user_name)
        cross_text = _format_cross_tail_for_ai(cross_tail, soul_id=soul_id) if cross_tail else ""
        if cross_text:
            safe["_cross_conversation_history"] = cross_text
        all_chat_history_for_ai = _format_all_chat_history_for_ai(
            current_history=history_for_ai,
            cross_tail=cross_tail,
            conversation_id=cid,
            soul_id=soul_id,
            chat_label=chat_label_for_prompt,
            current_user_text=display_current_user_text,
            current_user_name=_pick_str(safe, "user_name") or None,
            current_source_owner_id=current_row.get("source_owner_id"),
            user_id=uid,
            user_name=user_name,
            self_turn_directive=self_turn_directive or None,
            background_context_rows=background_context_rows,
        )

        should_build_default_queries = (
            uid
            and soul_id
            and retrieve_focus.strip()
            and state_row is not None
            and safe.get("queries") is None
        )
        should_rebuild_queries_for_cutoff = (
            current_whatsapp_active_since is not None
            and soul_id
            and retrieve_focus.strip()
        )
        if should_build_default_queries or should_rebuild_queries_for_cutoff:
            safe["queries"] = _build_retrieve_soul_context_queries(
                soul_id=soul_id,
                message=retrieve_focus,
                history=history_for_ai,
                state_row=state_row or {},
                all_categories_summary=all_categories_summary,
                anchor_context=anchor_context,
                conversation_id=cid,
                chat_label=chat_label_for_prompt,
                conversations_block=all_chat_history_for_ai or None,
                self_turn_directive=self_turn_directive or None,
                self_turn_label=self_turn_label or None,
            )

        out = await _run_retrieve(safe, conversation_id=cid, anchor_context=anchor_context, service=svc)

        if build_atomic_snapshot:
            scope = _extract_scope(safe)
            uid = str(scope.get("user_id") or "").strip()
            soul_id = str(scope.get("soul_id") or "").strip()
            if uid and soul_id:
                _state_row, soul_card, _db_path = _load_turn_state_and_soul_card(
                    cid,
                    user_id=uid,
                    soul_id=soul_id,
                )
                payload_soul_card = str(safe.get("soul_card") or "").strip() or None
                soul_card = payload_soul_card or soul_card
                response_chat_history_for_ai = _format_all_chat_history_for_ai(
                    current_history=history_for_ai,
                    cross_tail=cross_tail,
                    conversation_id=cid,
                    soul_id=soul_id,
                    chat_label=chat_label_for_prompt,
                    current_user_text=message,
                    current_user_name=_pick_str(safe, "user_name") or None,
                    current_source_owner_id=current_row.get("source_owner_id"),
                    user_id=uid,
                    user_name=user_name,
                    self_turn_directive=self_turn_directive,
                    background_context_rows=background_context_rows,
                )
                if not response_chat_history_for_ai.strip() and cid.startswith("chat:atomic-"):
                    response_chat_history_for_ai = "My Memory Map Conversations:"
                memory_cache = _normalize_memory_cache_impl(out.get("memory_cache"))
                intentions_active = _validate_intentions(out.get("intentions_active"))
                atomic_retrieve_rag = out.get("result")
                if isinstance(atomic_retrieve_rag, dict):
                    atomic_retrieve_rag = {**atomic_retrieve_rag, "items": []}
                system_base = _make_turn_identity_prompt(
                    soul_id,
                    anchor_context=anchor_context,
                    soul_card=soul_card,
                )
                context_block = _build_turn_context_block(
                    history=history_for_ai,
                    prior_context=out.get("prior_context"),
                    retrieve_rag=atomic_retrieve_rag,
                    all_categories_summary=all_categories_summary,
                    memory_cache=memory_cache,
                    intentions_active=intentions_active,
                    apimw_subconscious_insight=_state_row.get("apimw_subconscious_insight"),
                    conversations_block=response_chat_history_for_ai or None,
                    chat_label=chat_label_for_prompt,
                    conversation_id=cid,
                    soul_name=soul_id,
                    current_user_text=message,
                    self_turn_directive=self_turn_directive or None,
                    include_working_state=False,
                )
                out["atomic_snapshot_text"] = f"{system_base}\n\n{context_block}".strip()
                out["turn_prompt_source"] = "conversation_retrieve"

        want_turn_prompt = bool(safe.get("build_turn_prompt", False))

        if want_turn_prompt:
            scope = _extract_scope(safe)
            uid = str(scope.get("user_id") or "").strip()
            soul_id = str(scope.get("soul_id") or "").strip()
            turn_history = history_for_ai

            if uid and soul_id:
                _state_row, soul_card, _db_path = _load_turn_state_and_soul_card(
                    cid,
                    user_id=uid,
                    soul_id=soul_id,
                )
                payload_soul_card = str(safe.get("soul_card") or "").strip() or None
                soul_card = payload_soul_card or soul_card

                message = _pick_str(safe, "message", "query") or ""
                self_turn_directive = _pick_str(safe, "self_turn_directive") or ""
                self_turn_label = _pick_str(safe, "self_turn_label") or ""
                response_chat_history_for_ai = _format_all_chat_history_for_ai(
                    current_history=turn_history,
                    cross_tail=cross_tail,
                    conversation_id=cid,
                    soul_id=soul_id,
                    chat_label=chat_label_for_prompt,
                    current_user_text=message,
                    current_user_name=_pick_str(safe, "user_name") or None,
                    current_source_owner_id=current_row.get("source_owner_id"),
                    user_id=uid,
                    user_name=user_name,
                    self_turn_directive=self_turn_directive,
                    background_context_rows=background_context_rows,
                )
                memory_cache = _normalize_memory_cache_impl(out.get("memory_cache"))
                intentions_active = _validate_intentions(out.get("intentions_active"))

                out["turn_system_prompt"] = _make_turn_system_prompt(
                    soul_id,
                    attachment_workspace=_attachment_workspace(),
                    anchor_context=anchor_context,
                    soul_card=soul_card,
                    response_sentences=int(_CONFIG.get("turn_response_sentences", 3)),
                    allow_public_response=bool(safe.get("allow_public_response", True)),
                    include_activity_recap=bool(self_turn_directive),
                )
                out["turn_user_prompt"] = _build_turn_prompt(
                    user_message=message,
                    history=turn_history,
                    prior_context=out.get("prior_context"),
                    retrieve_rag=out.get("result"),
                    all_categories_summary=all_categories_summary,
                    memory_cache=memory_cache,
                    intentions_active=intentions_active,
                    apimw_subconscious_insight=_state_row.get("apimw_subconscious_insight"),
                    conversations_block=response_chat_history_for_ai or None,
                    chat_label=chat_label_for_prompt,
                    conversation_id=cid,
                    self_turn_directive=self_turn_directive or None,
                    self_turn_label=self_turn_label or None,
                    response_sentences=int(_CONFIG.get("turn_response_sentences", 3)),
                    allow_public_response=bool(safe.get("allow_public_response", True)),
                    include_activity_recap=bool(self_turn_directive),
                )
                out["turn_prompt_source"] = "conversation_retrieve"
            if current_whatsapp_active_since is not None:
                out["turn_prompt_active_since"] = current_whatsapp_active_since
            if is_live_turn:
                out["turn_history"] = turn_history

        result = out.get("result")
        result_categories = result.get("categories") if isinstance(result, dict) else None
        result_items = result.get("items") if isinstance(result, dict) else None
        result_resources = result.get("resources") if isinstance(result, dict) else None
        result_resource_candidates = result.get("resource_candidates") if isinstance(result, dict) else None
        queries = out.get("queries")
        fallback_queries = safe.get("queries")
        query_count = (
            queries
            if isinstance(queries, int) and not isinstance(queries, bool)
            else len(queries)
            if isinstance(queries, list)
            else len(fallback_queries)
            if isinstance(fallback_queries, list)
            else 0
        )
        _record_call(
            "conversation.retrieve",
            safe,
            ok=True,
            info={
                "queryCount": query_count,
                "resultCounts": {
                    "categories": len(result_categories) if isinstance(result_categories, list) else 0,
                    "items": len(result_items) if isinstance(result_items, list) else 0,
                    "resources": len(result_resources) if isinstance(result_resources, list) else 0,
                    "visualCandidates": sum(
                        len(rows) for rows in result_resource_candidates.values() if isinstance(rows, list)
                    ) if isinstance(result_resource_candidates, dict) else 0,
                },
                "where": _extract_retrieve_where({**safe, "conversation_id": cid}),
                "method": out.get("method"),
                "conversationId": cid,
                "persistedState": bool(out.get("state")),
            },
        )
        return out
    except HTTPException:
        _record_call(
            "conversation.retrieve", payload, ok=False, error="HTTPException"
        )
        raise
    except Exception as exc:
        _record_call(
            "conversation.retrieve",
            payload,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
        _raise_upstream_http_error(exc, op="conversation.retrieve")


# ---- Turn state helpers + conversation turn endpoints ----

def _build_cross_conversation_payload(
    cid: str,
    uid: str,
    soul_id: str,
    safe: dict[str, Any],
    trigger_history: list[dict[str, Any]],
    digest_cursor: int,
    trigger_memorize_default: bool = True,
    trigger_web_source: bool = False,
    strict_sources: bool = False,
    filing_policy: dict[str, bool] | None = None,
) -> dict[str, Any] | None:
    """Merge unmemorized tails from all conversations into one memorize payload."""
    db_path = _sqlite_current_path(uid, soul_id)
    if db_path is None or not db_path.exists():
        return None

    trigger_label = _message_log.derive_source_label(cid)
    trigger_memorize_raw = safe.get("memorize_chat")
    trigger_memorize = _cross_history._source_memorize_policy(
        cid, {"memorize_chat": trigger_memorize_raw if isinstance(trigger_memorize_raw, bool)
              else trigger_memorize_default}, filing_policy,
    )
    trigger_chat_name = str(safe.get("chat_name") or "").strip()
    trigger_tail = (_normalize_conversation(trigger_history)
                    if trigger_memorize is not None and not _sillytavern_source_deleted(cid, uid, soul_id) else [])

    for i, msg in enumerate(trigger_tail):
        msg["source_label"] = trigger_label
        msg["source_conversation_id"] = cid
        raw = trigger_history[i]
        raw_index = raw.get("source_conversation_index")
        if raw_index is not None:
            msg["source_conversation_index"] = raw_index
        else:
            msg["source_conversation_index"] = digest_cursor + 1 + i
        if trigger_web_source:
            msg["source_message_id"] = raw.get("source_message_id")
        msg["memorize_chat"] = trigger_memorize
        if trigger_chat_name and not str(msg.get("chat_name") or "").strip():
            msg["chat_name"] = trigger_chat_name
        ts = msg.get("ts_ms")
        if isinstance(ts, (int, float)) and "received_at" not in msg:
            msg["received_at"] = datetime.fromtimestamp(ts / 1000.0, tz=UTC).isoformat()

    con = _sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        trigger_row = con.execute(
            "SELECT import_state FROM conversations WHERE conversation_id = ? AND user_id = ? AND soul_id = ?",
            (cid, uid, soul_id),
        ).fetchone()
        import_state = json.loads(trigger_row["import_state"]) if trigger_row and trigger_row["import_state"] else None
        other_tails = _load_cross_memorize_tails_from_sources(
            con,
            user_id=uid,
            soul_id=soul_id,
            exclude_conversation_id=cid,
            strict=strict_sources,
            **({"filing_policy": filing_policy} if filing_policy else {}),
        )
        rolling_summaries = _read_background_rolling_summaries_from_conversations(
            con,
            filing_policy=filing_policy,
        )
    finally:
        con.close()

    if import_state is not None and not cid.startswith("import:dm:"):
        trigger_tail = _conversation_sources.slice_tail_with_floor(
            trigger_tail, since_cursor=import_state["history_end_index"] - 1,
            recent_fallback_messages=0,
        )
    final_cursors: dict[str, dict[str, Any]] = {}
    if trigger_tail:
        trigger_checkpoint = _source_cursor_checkpoint(trigger_tail, web_source=trigger_web_source)
        if trigger_checkpoint is None:
            raise RuntimeError(
                f"memorize tail has no checkpoint for {cid}; "
                "repair the conversation cursor with patch_conversation_state_endpoint"
            )
        trigger_checkpoint["memory_producing"] = trigger_memorize
        final_cursors[cid] = trigger_checkpoint
    all_messages = list(trigger_tail)

    for other_cid, tail_msgs in other_tails.items():
        if not tail_msgs:
            continue
        source_label = _message_log.derive_source_label(other_cid)
        web_source = source_label.startswith("whatsapp:")
        final_cursor = _source_cursor_checkpoint(tail_msgs, web_source=web_source)
        if final_cursor is not None:
            final_cursor["memory_producing"] = any(
                msg.get("memorize_chat") is not False
                for msg in tail_msgs
                if isinstance(msg, dict)
            )
            final_cursors[other_cid] = final_cursor
        all_messages.extend(tail_msgs)

    if not all_messages:
        return None
    all_messages.sort(key=_cross_history.message_sort_key)

    return {
        **safe,
        "conversation_id": cid,
        "conversation": all_messages,
        "user": {"user_id": uid, "soul_id": soul_id, "conversation_id": cid},
        "_cross_memorize": True,
        "_final_cursors": final_cursors,
        "_background_rolling_summaries": rolling_summaries,
    }


def _estimate_primary_memorize_tokens(messages: list[dict[str, Any]]) -> int:
    primary = [
        {"content": str(msg.get("content") or "")}
        for msg in messages
        if bool(msg.get("memorize_chat", True))
    ]
    return _estimate_tokens(primary)


@app.get(f"{_DIAG_PREFIX}/diag/memorize/pending")
@app.get("/diag/memorize/pending", operation_id="diag_memorize_pending")
async def diag_memorize_pending(user_id: str = "", soul_id: str = ""):
    """Read-only snapshot of memorize pressure: summed unmemorized primary tokens vs threshold."""
    uid = user_id.strip()
    sid = soul_id.strip()
    db_path = _sqlite_current_path(uid or None, sid or None)
    if db_path is None:
        return {"ok": False, "reason": "soul_id_required"}
    if not db_path.exists():
        return {"ok": False, "reason": "sqlite_file_missing", "path": str(db_path)}
    con = _sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        _sqlite_ensure_conversation_state_schema(con)
        source_warning = None
        source_warnings = []
        try:
            tails = _load_cross_memorize_tails_from_sources(con, user_id=uid, soul_id=sid, strict=True,
                                                          source_warnings=source_warnings)
            source_warning = "; ".join(source_warnings) or None
        except HTTPException as exc:
            cause = exc.__cause__
            if exc.status_code != 409 or not _conversation_sources.is_source_unavailable_error(cause):
                raise
            source_warning = str(exc.detail)
            tails = {}
        scope_sql = "soul_id = ?" + (" AND user_id = ?" if uid else "")
        scope_params = (sid, uid) if uid else (sid,)
        pending_rows = [
            row
            for row in con.execute(
                "SELECT conversation_id, pending_segment_ids, last_memorize_at "
                f"FROM conversations WHERE {scope_sql} "
                "ORDER BY last_memorize_at, conversation_id",
                scope_params,
            ).fetchall()
            if _normalize_text_list(row["pending_segment_ids"])
        ]
        pending_consolidation_segments = sum(
            len(_normalize_text_list(row["pending_segment_ids"]))
            for row in pending_rows
        )
        retry_conversation_id = (
            str(pending_rows[0]["conversation_id"]) if pending_rows else None
        )
        soul_status = _soul_state.read(con)
        merged = [msg for tail in tails.values() for msg in tail]
        merged.sort(key=_cross_history.message_sort_key)
        for msg in merged:
            if msg.get("ts_ms") is None:
                ts_ms = _parse_turn_ts_ms(msg.get("received_at"))
                if ts_ms is not None:
                    msg["ts_ms"] = ts_ms
        primary_messages = [msg for msg in merged
                            if msg.get("event_kind") != "image" and bool(msg.get("memorize_chat", True))]
        context_load_has_chat = any(str(msg.get("content") or "").split() for msg in primary_messages)
        context_load = None
        if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'categories'").fetchone():
            categories = [MemoryCategory.model_validate(dict(row)) for row in con.execute(
                "SELECT id, name, description, summary, kind, anchor_role, last_evidence_at, "
                "created_at, updated_at FROM categories WHERE user_id = ? AND soul_id = ?",
                (uid, sid),
            )]
            context_load = estimate_memorize_context_load(
                categories=categories, narrative_self=soul_status.get("narrative_self"),
                memorize_config=MemorizeConfig(min_chunk_tokens=_MIN_CHUNK_TOKENS), user_id=uid,
                primary_messages=primary_messages, soul_name=sid,
            )
    finally:
        con.close()
    summed = _estimate_primary_memorize_tokens(merged) if source_warning is None else None
    threshold = _MIN_CHUNK_TOKENS
    now = datetime.now(UTC)
    last_consolidation_at = parse_iso_datetime(soul_status.get("last_consolidation_at"))
    consolidation_age_days = (
        max(0.0, (now - last_consolidation_at).total_seconds() / 86400.0)
        if last_consolidation_at is not None
        else None
    )
    consolidation_error, consolidation_error_at = _active_consolidation_failure(
        soul_status
    )
    consolidation_running = (uid, sid) in _CONSOLIDATION_RUNNING
    consolidation_overdue = (
        pending_consolidation_segments > 0
        and not consolidation_running
        and (
            bool(consolidation_error)
            or (
                consolidation_age_days is not None
                and consolidation_age_days >= 2 * _consolidation_interval_days_from_cfg(_CONFIG)
            )
        )
    )
    consolidation_state = (
        "running"
        if consolidation_running
        else "error"
        if pending_consolidation_segments and consolidation_error
        else "overdue"
        if consolidation_overdue
        else "ok"
    )
    pause_reason = _soul_activity_pause(uid, sid, soul_status)
    memory_failure = soul_status.get("memorize_failure")
    memory_running = _memorize_lock_key(uid, sid) in _FORCED_MEMORIZE_INFLIGHT
    _import_cid, imported = _soul_import_state(uid, sid)
    import_failed = imported.get("error") and (
        _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, sid)) is not True
        or _import_routes.import_retry_running(sys.modules[__name__], _memorize_lock_key(uid, sid))
    )
    retry_operation = ("import" if imported and (
                           import_failed
                           or ((imported.get("ordinary_waiting") or memory_failure) and imported["stage"] != "complete"))
                       else "memorize" if memory_failure and memory_failure.get("segment_work")
                       else "consolidation" if imported.get("ordinary_waiting") and consolidation_error
                       else "memorize" if memory_failure and (memory_failure.get("paused") or
                           _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, sid)) is not False)
                       else "consolidation" if _soul_state.activity_pause(
                           soul_status, memorize_running=_FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, sid)) is False,
                           consolidation_running=_CONSOLIDATION_RUNNING.get((uid, sid)) is False)
                       else "memorize" if imported.get("ordinary_waiting")
                       else "consolidation" if pause_reason else None)
    if retry_operation == "import":
        pause_reason = ("Import failed. Retry in Echo." if import_failed
                        else "Waiting for import before Memorize.")
    elif retry_operation == "consolidation" and imported.get("ordinary_waiting") and consolidation_error:
        pause_reason = consolidation_error
    return {
        "soul_id": sid, "paused": bool(pause_reason), "pause_reason": pause_reason,
        "retry_operation": retry_operation, "consolidation_running": consolidation_running,
        "memorize_failure": memory_failure, "memorize_running": memory_running,
        "import_running": _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, sid)) is True,
        "progress": _memorize_endpoint.memorize_progress_endpoint(
            uid, sid, memorize_lock_key=_memorize_lock_key, memorize_progress=_MEMORIZE_PROGRESS,
        ),
        "summed_unmemorized_tokens": summed,
        "context_load_tokens": context_load,
        "context_load_has_chat": context_load_has_chat,
        "source_warning": source_warning,
        "threshold": threshold,
        "pct": (round(summed * 100 / threshold) if threshold else 0) if summed is not None else None,
        "sleep_gap_ready": (_unmemorized_sleep_gap_detected(merged, -1, {}, min_chunk_tokens=0)
                            if source_warning is None else None),
        "pending_consolidation_segments": pending_consolidation_segments,
        "last_consolidation_at": (
            last_consolidation_at.isoformat() if last_consolidation_at is not None else None
        ),
        "consolidation_age_days": (
            round(consolidation_age_days, 1) if consolidation_age_days is not None else None
        ),
        "consolidation_state": consolidation_state,
        "retry_conversation_id": retry_conversation_id,
        "last_consolidation_error": consolidation_error,
        "last_consolidation_error_at": (
            consolidation_error_at.isoformat() if consolidation_error_at is not None else None
        ),
        "computed_at": datetime.now(UTC).isoformat(),
    }


def _prepare_auto_memorize(
    cid: str,
    uid: str,
    soul_id: str,
    safe: dict[str, Any],
    conversation_state: dict[str, Any],
    history_full: list[dict[str, Any]],
    *,
    dry_run: bool,
    capture: bool = True,
) -> tuple[int, dict[str, Any] | None]:
    if _soul_activity_pause(uid, soul_id, conversation_state):
        return 0, None
    if _cross_history._source_memorize_policy(cid, conversation_state) is not True:
        return 0, None
    digest_cursor = _effective_digest_cursor_from_row(conversation_state)
    if conversation_state.get("import_state") is not None and not cid.startswith("import:dm:"):
        digest_cursor = max(digest_cursor, conversation_state["import_state"]["history_end_index"] - 1)
    _, hermes_home_path, _, _ = _resolve_cross_source_paths()
    try:
        resolved_cursor, min_timestamp, trigger_web_source = _resolve_source_cursor(
            cid,
            digest_cursor,
            conversation_state.get("digest_cursor_source_message_id"),
            conversation_state.get("digest_cursor_ts"),
            rolling=False,
            hermes_home_path=hermes_home_path,
        )
    except Exception as exc:
        if not _cross_history._whatsapp_source_unavailable(cid, exc):
            raise
        logger.error("Automatic WhatsApp source read failed for %s; skipping: %s", cid, exc, exc_info=True)
        return 0, None
    primary_history = history_full
    if min_timestamp is not None:
        primary_history = [
            row for row in primary_history
            if int(row.get("ts_ms") or 0) >= min_timestamp * 1000
        ]
    unmemorized_history = _conversation_sources.slice_tail_with_floor(
        primary_history,
        since_cursor=resolved_cursor,
        recent_fallback_messages=0,
    )
    unmemorized_tokens = _estimate_unmemorized_tokens(unmemorized_history, -1)
    if dry_run or not unmemorized_history:
        return unmemorized_tokens, None
    if not _unmemorized_sleep_gap_detected(
        unmemorized_history,
        -1,
        safe,
        min_chunk_tokens=0,
    ):
        return unmemorized_tokens, None
    if (safe.get("memorize_chat") is not False and unmemorized_tokens >= _MIN_CHUNK_TOKENS
            and _defer_memorize_for_import(cid, uid, soul_id)):
        return unmemorized_tokens, None
    if not capture:
        return unmemorized_tokens, None
    try:
        payload = _build_cross_conversation_payload(
            cid,
            uid,
            soul_id,
            safe,
            unmemorized_history,
            digest_cursor,
            True,
            trigger_web_source=trigger_web_source,
            strict_sources=True,
        )
        if payload is None:
            return unmemorized_tokens, None
        unmemorized_tokens = _estimate_primary_memorize_tokens(
            list(payload.get("conversation") or [])
        )
        return unmemorized_tokens, payload if unmemorized_tokens >= _MIN_CHUNK_TOKENS else None
    except Exception as exc:
        cause = exc.__cause__ if isinstance(exc, HTTPException) else exc
        if not _conversation_sources.is_source_unavailable_error(cause) or (
            isinstance(exc, HTTPException) and exc.status_code != 409
        ):
            raise
        logger.error("forced memorize source assembly failed for conversation_id=%s: %s", cid, exc)
        _set_background_error(
            cid,
            soul_id=soul_id,
            user_id=uid,
            code="forced_memorize_source_failed",
            detail=f"{type(exc).__name__}: {exc}",
        )
        _import_cid, imported = _soul_import_state(uid, soul_id)
        if not imported or (imported["stage"] == "complete" and
                            _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, soul_id)) is not True):
            _write_conversation_state(cid, user_id=uid, soul_id=soul_id, updates={"memorize_failure": {
                "conversation_id": cid, "paused": True, "error": f"Memorize source unavailable: {exc}"[:300],
                "targets": {}, "failure_id": uuid.uuid4().hex,
            }})
        return unmemorized_tokens, None


def _auto_memorize_scope(
    cid: str,
    uid: str,
    soul_id: str,
    safe: dict[str, Any],
    history_full: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "conversation_id": cid,
        "user_id": uid,
        "soul_id": soul_id,
    }


async def _finish_memorize_claim(marker: str, success: bool) -> None:
    with _STATE_LOCK:
        historical = _FORCED_MEMORIZE_INFLIGHT.pop(marker, None) is True
        recheck = _FORCED_MEMORIZE_RECHECK.get(marker)
        progress = _MEMORIZE_PROGRESS.get(marker, {})
        progress["active"] = False
        _MEMORIZE_CANCEL.discard(marker)
        bounds = progress.pop("_st_cursor_ceiling", {})
        processed = progress.pop("_processed_rows", [])
        if historical or recheck is None:
            _FORCED_MEMORIZE_RECHECK.pop(marker, None)
            return
        payload = recheck["payload"]
        rewound = {cid for cid in recheck["pre_rewind"]
                   if cid in bounds and bounds[cid]["ceiling"] < bounds[cid]["end"]}
        if rewound:
            def identity(row):
                return tuple(row.get(key) for key in ("source_conversation_id", "source_conversation_index",
                    "content", "ts_ms", "role", "name", "memorize_chat"))
            committed = {identity(row) for row in processed if row.get("source_conversation_id") in rewound}
            payload["conversation"] = [row for row in payload.get("conversation", [])
                                       if row.get("source_conversation_id") not in rewound or identity(row) not in committed]
        uid, sid = str(recheck["scope"]["user_id"]), str(recheck["scope"]["soul_id"])
        if _soul_state.activity_pause(
            _paid_work_state(uid, sid), memorize_running=False,
            consolidation_running=_CONSOLIDATION_RUNNING.get((uid, sid)) is False,
        ):
            return
        _FORCED_MEMORIZE_RECHECK.pop(marker, None)
        if not success:
            return
    # Re-admit without an await gap, but do not reacquire the non-reentrant lock inside itself.
    _schedule_auto_memorize(payload, recheck["scope"])


def _defer_memorize_for_import(cid: str, uid: str, soul_id: str) -> bool:
    import_cid, imported = _soul_import_state(uid, soul_id)
    if not imported or (imported["stage"] == "complete" and
                        _FORCED_MEMORIZE_INFLIGHT.get(_memorize_lock_key(uid, soul_id)) is not True):
        return False
    _write_conversation_state(import_cid, user_id=uid, soul_id=soul_id,
                              updates={"import_ordinary_waiting": cid})
    return True


def _schedule_auto_memorize(
    payload: dict[str, Any], scope: dict[str, Any]
) -> Literal["launched", "coalesced"]:
    marker = _memorize_lock_key(str(scope["user_id"]), str(scope["soul_id"]))
    payload = deepcopy(payload)
    payload["_automatic_memorize"] = True
    _register_memorize_bounds(payload, marker, register=False)
    with _STATE_LOCK:
        if _defer_memorize_for_import(str(scope["conversation_id"]), str(scope["user_id"]), str(scope["soul_id"])):
            return "coalesced"
        if marker in _FORCED_MEMORIZE_INFLIGHT or (str(scope["user_id"]), str(scope["soul_id"])) in _CONSOLIDATION_RUNNING:
            active = _MEMORIZE_PROGRESS.get(marker, {}).get("_st_cursor_ceiling", {})
            _FORCED_MEMORIZE_RECHECK[marker] = {
                "payload": payload, "scope": dict(scope),
                "pre_rewind": [cid for cid, bound in active.items() if bound["ceiling"] == bound["end"]],
            }
            return "coalesced"
        cid, uid, sid = str(scope["conversation_id"]), str(scope["user_id"]), str(scope["soul_id"])
        fields = ("_final_cursors", "_background_rolling_summaries", "_st_cursor_ceiling")
        sources = {cid, *(str(row.get("source_conversation_id") or cid) for row in payload.get("conversation", []))}
        for field in fields:
            sources.update(payload.get(field, {}))
        deleted = {source for source in sources if _sillytavern_source_deleted(source, uid, sid)}
        if deleted:
            payload["conversation"] = [row for row in payload.get("conversation", [])
                                       if str(row.get("source_conversation_id") or cid) not in deleted]
            for field in fields:
                if field in payload:
                    payload[field] = {source: value for source, value in payload[field].items() if source not in deleted}
        _FORCED_MEMORIZE_INFLIGHT[marker] = False
        _register_memorize_bounds(payload, marker)
        _memorize_endpoint._set_memorize_progress(_MEMORIZE_PROGRESS, marker, active=True, phase="accepted", current=0, total=1)
    try:
        task = asyncio.create_task(_run_forced_memorize_from_turn(payload))
    except Exception:
        with _STATE_LOCK:
            _FORCED_MEMORIZE_INFLIGHT.pop(marker, None)
        raise
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return "launched"


def _turn_state_read(
    cid: str,
    uid: str,
    soul_id: str,
    safe: dict[str, Any],
    state_override_cache: list[str],
    dry_run: bool,
    history_full: list[dict[str, Any]],
) -> tuple[
    dict[str, Any],
    Any,
    Any,
    list[str],
    list[dict[str, str]],
    int,
    "dict[str, Any] | None",
]:
    conversation_state, soul_card, db_path = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=soul_id)
    request_soul_card = str(safe.get("soul_card") or "").strip() or None
    soul_card = request_soul_card or soul_card
    memory_cache_before = list(state_override_cache)
    intentions_before = _validate_intentions(conversation_state.get("intentions_active"))
    unmemorized_tokens, queued_memorize_payload = _prepare_auto_memorize(
        cid,
        uid,
        soul_id,
        safe,
        conversation_state,
        history_full,
        dry_run=dry_run,
        capture=False,
    )
    return (
        conversation_state,
        soul_card,
        db_path,
        memory_cache_before,
        intentions_before,
        unmemorized_tokens,
        queued_memorize_payload,
    )


def _turn_state_write(
    cid: str,
    uid: str,
    soul_id: str,
    cache_entry: str,
    annulment_ids: list[str],
    retrieval_ids_since_consolidation: list[str],
    memorize_chat: bool | None = None,
    *,
    svc: MemoryService,
    scope: dict[str, Any],
    prepared_annulments: list[dict[str, Any]],
) -> tuple[dict[str, Any], Any, list[str]]:
    with _annulment_write_session(svc, prepared_annulments) as (session, con):
        if con is None:
            latest_state_row, _, _ = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=soul_id)
        else:
            latest_state_row = _soul_state.read(con)
        current_memory_cache = _normalize_memory_cache_impl(latest_state_row.get("memory_cache"))
        current_intentions = _validate_intentions(latest_state_row.get("intentions_active"))
        next_memory_cache = (
            _append_memory_cache_entry(current_memory_cache, cache_entry)
            if cache_entry
            else list(current_memory_cache)
        )
        next_intentions, annulled_intentions, annulment_memory_ids = _persist_actual_annulments(
            svc=svc,
            scope=scope,
            conversation_id=cid,
            current_intentions=current_intentions,
            annulment_ids=[item_id for item_id in annulment_ids if item_id],
            prepared=prepared_annulments,
            session=session,
        )
        updates: dict[str, Any] = {
            "intentions_active": next_intentions,
            "memory_cache": next_memory_cache,
        }
        if not _TURN_PRESERVE_UNDO.get():
            updates["undo_snapshot"] = {
                "turn_id": str(uuid.uuid4()),
                "memory_cache_entry": next_memory_cache[-1] if cache_entry else None,
                "annulled_intentions": annulled_intentions,
                "annulment_memory_ids": list(annulment_memory_ids or []),
            }
        if retrieval_ids_since_consolidation:
            updates["append_retrieval_ids_since_consolidation"] = retrieval_ids_since_consolidation
        if isinstance(memorize_chat, bool):
            updates["memorize_chat"] = memorize_chat
        updates["prior_context"] = None
        updates["apimw_subconscious_insight"] = None
        state_out, state_path = _write_conversation_state(
            cid,
            soul_id=soul_id,
            user_id=uid,
            updates=updates,
            connection=con,
        )
    return state_out, state_path, annulment_memory_ids


@app.post("/conversation/{conversation_id}/turn", operation_id="conversation_turn")
async def conversation_turn(
    conversation_id: str,
    payload: dict[str, Any] = Body(...),
):
    cid = _canonical_conversation_id(conversation_id)
    try:
        if not cid:
            raise HTTPException(status_code=400, detail="conversation_id is required")

        safe = _safe_payload(payload)

        scope = _extract_retrieve_where(safe) or {}

        uid = str(scope.get("user_id") or "").strip()
        soul_id = str(scope.get("soul_id") or "").strip()
        if not uid or not soul_id:
            raise HTTPException(status_code=400, detail="user_id and soul_id required")
        _require_soul_active(uid, soul_id)

        message = str(safe.get("message") or "").strip()
        self_turn_directive = str(safe.get("self_turn_directive") or "").strip()
        if not message and not self_turn_directive:
            raise HTTPException(status_code=400, detail="message or self_turn_directive is required")

        current_whatsapp_active_since = _current_whatsapp_active_since_for_soul(cid, soul_id)
        is_live_turn = bool(safe.get("is_live_turn")) and _message_log.derive_source_label(cid).startswith("whatsapp:")
        history_full = _prepare_current_whatsapp_history(
            conversation_id=cid,
            soul_id=soul_id,
            raw_history=safe.get("history"),
            active_since=current_whatsapp_active_since,
            load_source_history=bool(safe.get("load_source_history")),
            external_message_id=safe.get("external_message_id"),
            is_live_turn=is_live_turn,
            op="conversation.turn",
        )
        safe["history"] = history_full
        _stamp_assistant_display_name(history_full, soul_id)
        prompt_override_payload_raw = safe.get("prompt_override_payload")
        if not isinstance(prompt_override_payload_raw, dict):
            raise HTTPException(status_code=400, detail="prompt_override_payload is required")
        prompt_override_payload = dict(prompt_override_payload_raw)
        if (
            current_whatsapp_active_since is not None
            and str(prompt_override_payload.get("generated_by") or "").strip()
            != "conversation_retrieve"
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "prompt_override_payload must be generated by conversation_retrieve "
                    "when WhatsApp active_since cutoff is active"
                ),
            )
        if current_whatsapp_active_since is not None:
            try:
                prompt_active_since = float(prompt_override_payload.get("active_since"))
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "prompt_override_payload.active_since must match current "
                        "WhatsApp active_since cutoff"
                    ),
                ) from exc
            if prompt_active_since != current_whatsapp_active_since:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "prompt_override_payload.active_since must match current "
                        "WhatsApp active_since cutoff"
                    ),
                )
        override_user_prompt = str(prompt_override_payload.get("user_prompt", "")).strip()
        if not override_user_prompt:
            raise HTTPException(
                status_code=400,
                detail="prompt_override_payload.user_prompt is required",
            )
        override_system_prompt = str(prompt_override_payload.get("system_prompt", "")).strip()
        override_retrieve_rag = prompt_override_payload.get("retrieve_rag")
        if not isinstance(override_retrieve_rag, dict):
            raise HTTPException(
                status_code=400,
                detail="prompt_override_payload.retrieve_rag is required",
            )
        override_memory_cache_raw = prompt_override_payload.get("memory_cache")
        if not isinstance(override_memory_cache_raw, list):
            raise HTTPException(
                status_code=400,
                detail="prompt_override_payload.memory_cache is required",
            )
        override_memory_cache: list[str] = _normalize_memory_cache_impl(override_memory_cache_raw)
        override_retrieve_ms = prompt_override_payload.get("retrieve_ms")
        retrieve_ms = int(override_retrieve_ms) if isinstance(override_retrieve_ms, (int, float)) else 0
        dry_run = bool(safe.get("dry_run", False))
        run_apimw = _retrieve_apimw_enabled_from_cfg(_CONFIG)
        include_debug = bool(safe.get("debug", False))
        memorize_chat_raw = safe.get("memorize_chat")
        memorize_chat = memorize_chat_raw if isinstance(memorize_chat_raw, bool) else None
        allow_public_response = bool(safe.get("allow_public_response", True))
        if dry_run:
            run_apimw = False

        safe["user"] = {"user_id": uid, "soul_id": soul_id, "conversation_id": cid}
        safe["conversation_id"] = cid
        trace_id_raw = safe.get("trace_id")
        if trace_id_raw is not None and not isinstance(trace_id_raw, str):
            raise HTTPException(status_code=400, detail="'trace_id' must be a string")
        trace_id = str(trace_id_raw or "").strip() or None

        state_lock = _get_memorize_lock(_memorize_lock_key(uid, soul_id))

        async with state_lock:
            (
                conversation_state_before,
                soul_card,
                db_path,
                memory_cache_before,
                intentions_before,
                unmemorized_tokens,
                queued_memorize_payload,
            ) = _turn_state_read(
                cid, uid, soul_id, safe, override_memory_cache,
                dry_run, history_full,
            )

        generation_config = _load_soul_gen_config(_CONFIG, uid, soul_id, logger=logger)
        turn_temperature: float = float(generation_config.get("temperature", 0.2))
        turn_response_format: Any = {"type": "json_object"}

        reply_operation = "st_reply" if _message_log.derive_source_label(cid) == "sillytavern" and not self_turn_directive else "other_reply"
        memory_service = _get_service_from_payload(safe, operation=reply_operation)
        rollup_service = None
        if not dry_run and not bool(conversation_state_before.get("memorize_chat", True) if memorize_chat is None else memorize_chat):
            rollup_service = _get_service_from_payload(safe, operation="rollup")
        continuation_service = memory_service
        if not dry_run and not memory_service._claude_code and bool(_CONFIG.get("claude_code", False)):
            continuation_service = _get_service_from_payload(safe, operation="other_reply")
        current_row = _label_owner_messages([{
            "role": "user" if cid.startswith(("whatsapp:", "chat:atomic-", "mentra:")) else "unknown",
            "name": _pick_str(safe, "user_name"), "source_owner_id": safe.get("source_owner_id"),
        }], user_id=uid, user_name=memory_service.user_config.user_name, conversation_id=cid)[0]
        safe["user_name"] = current_row.get("name")
        safe["source_owner_id"] = current_row.get("source_owner_id")
        turn_system_prompt = override_system_prompt or _make_turn_system_prompt(
            soul_id,
            attachment_workspace=_attachment_workspace(),
            anchor_context=_render_anchor_context(
                memory_service._get_database().memory_category_repo.list_anchor_categories(
                    {"user_id": uid, "soul_id": soul_id}
                )
            ),
            soul_card=soul_card,
            response_sentences=int(_CONFIG.get("turn_response_sentences", 3)),
            allow_public_response=allow_public_response,
            include_activity_recap=bool(self_turn_directive),
        )
        turn_user_prompt = override_user_prompt

        generation_metadata = _turn_generation_metadata(memory_service)
        turn_started_at = time.monotonic()
        turn_contract: dict[str, Any] | None = None
        use_claude_session = memory_service._claude_code
        turn_session_id = str(uuid.uuid4()) if use_claude_session else None
        if turn_session_id:
            logger.info("conversation_turn: claude session_id=%s conversation_id=%s", turn_session_id, cid)
        chat_kwargs = {"session_id": turn_session_id} if turn_session_id else {}
        turn_response_raw = await memory_service.chat(
            turn_user_prompt,
            system_prompt=turn_system_prompt,
            temperature=turn_temperature,
            response_format=turn_response_format,
            op="turn",
            step="respond",
            trace_id=trace_id,
            **chat_kwargs,
        )
        try:
            turn_contract = _parse_turn_contract(
                turn_response_raw,
                allow_public_response=allow_public_response,
                attachment_workspace=_attachment_workspace(),
            )
        except Exception as exc:
            raw_snippet = str(turn_response_raw or "")[:200]
            raise HTTPException(
                status_code=502,
                detail=f"turn contract parse failure: {exc}; raw={raw_snippet!r}",
            ) from exc
        turn_ms = int((time.monotonic() - turn_started_at) * 1000)

        if self_turn_directive and not dry_run:
            _record_activity_message(
                user_id=uid,
                soul_id=soul_id,
                recap=_activity_recap_from_contract(turn_contract),
            )

        turn_cache_entry = str(turn_contract.get("cache_entry") or "").strip()
        normalized_annulments = turn_contract["annulments"]
        # Scheduled wakes publish first; ordinary replies retain their atomic state/Undo write.
        publish_reply = _TURN_REPLY_PUBLISHER.get()
        if not dry_run and publish_reply is not None:
            publish_reply(turn_contract)
        turn_annulment_ids = [
            row["intention_id"]
            for row in normalized_annulments
        ]

        conversation_state_after = conversation_state_before
        conversation_state_path = db_path
        annulment_memory_ids: list[str] = []

        if not dry_run:
            retrieved_item_ids = _extract_result_item_ids(override_retrieve_rag)
            scope = {"user_id": uid, "soul_id": soul_id}
            prepared_annulments = await _prepare_annulment_memories(
                svc=memory_service,
                intentions_before=intentions_before,
                annulments=normalized_annulments,
            )
            async with state_lock:
                write_service = (_get_service_from_payload(safe, operation=reply_operation)
                                 if prepared_annulments and not _annulment_service_current(memory_service, scope)
                                 else memory_service)
                (
                    conversation_state_after,
                    conversation_state_path,
                    annulment_memory_ids,
                ) = _turn_state_write(
                    cid, uid, soul_id,
                    turn_cache_entry, turn_annulment_ids,
                    retrieved_item_ids,
                    memorize_chat=memorize_chat,
                    svc=write_service,
                    scope=scope,
                    prepared_annulments=prepared_annulments,
                )
                if not _TURN_PRESERVE_UNDO.get():
                    generation_metadata["turn_id"] = conversation_state_after["undo_snapshot"]["turn_id"]
            if not bool(conversation_state_after.get("memorize_chat", True)):
                _queue_background_rollup_task(
                    conversation_id=cid,
                    user_id=uid,
                    soul_id=soul_id,
                    safe_payload=safe,
                    service=rollup_service,
                )

        apimw_status = "skipped_dry_run" if dry_run else "not_started"
        if (not dry_run) and run_apimw:
            apimw_status = _turn_launch_apimw(
                cid, uid, soul_id, safe, _label_owner_messages(
                    history_full, user_id=uid, user_name=memory_service.user_config.user_name,
                    conversation_id=cid,
                ),
            )

        response_target = str(turn_contract.get("response_target") or "").strip().lower()
        if response_target not in {"respond", "listen", "observe", "private"}:
            raise HTTPException(status_code=502, detail="turn contract missing or invalid response_target")
        response_text = str(turn_contract.get("response") or "").strip()
        attachment = turn_contract.get("attachment") or None
        continuation_reason = str(turn_contract.get("continue_reason") or "").strip()
        continuation_queued = False
        if not dry_run and continuation_reason:
            if turn_contract.get("continue_at"):
                continuation_queued = bool(
                    _schedule_free_turn_follow_up(
                        user_id=uid,
                        soul_id=soul_id,
                        conversation_id=cid,
                        continue_at=str(turn_contract.get("continue_at") or ""),
                        continue_reason=continuation_reason,
                        safe_payload=safe,
                        turn_id=generation_metadata.get("turn_id"),
                    )
                )
            elif continuation_service._claude_code:
                continuation_queued = _queue_free_turn_chain(
                    service=continuation_service,
                    user_id=uid,
                    soul_id=soul_id,
                    conversation_id=cid,
                    session_id=turn_session_id,
                    initial_reason=continuation_reason,
                    initial_contract=turn_contract,
                    safe_payload=safe,
                    soul_card=str(conversation_state_before.get("narrative_self") or "").strip() or None,
                    initial_context=turn_user_prompt if not turn_session_id else "",
                )
            else:
                logger.warning("free_turn: continuation requested but claude_code is disabled")

        # Enforce response_target contract:
        # - listen/observe: nothing is sent.
        # - respond: if chat_name is missing, proceed but log loudly.
        # - private: passes through; routing to the human's private chat is
        #   hermes-side (see HANDOFF for the wiring task).
        if response_target in {"listen", "observe"}:
            response_text = ""
        elif response_target == "respond":
            chat_name = str(safe.get("chat_name") or "").strip()
            if not chat_name:
                logger.warning(
                    "conversation_turn: missing chat_name for respond; continuing without chat label"
                )

        queued_response = None
        if attachment and not dry_run and publish_reply is None:
            if response_target in {"respond", "private"} and cid.startswith("whatsapp:"):
                out_id = _free_turn._queue_free_turn_reply(
                    turn_contract,
                    user_id=uid,
                    soul_id=soul_id,
                    conversation_id=cid,
                    metadata={"source": "turn_attachment"},
                    insert_whatsapp_outbound=_insert_whatsapp_outbound,
                )
                queued_response = response_text
                response_text = ""
                logger.info(
                    "conversation_turn: queued attachment outbound %s target=%s",
                    out_id,
                    response_target,
                )
            elif not cid.startswith("whatsapp:"):
                logger.error(
                    "conversation_turn: attachment dropped — not a WhatsApp conversation (cid=%s)", cid
                )
            else:
                logger.error(
                    "conversation_turn: attachment dropped — response_target=%s cannot carry attachment",
                    response_target,
                )

        forced_memorize_scheduled = False
        if not dry_run and _message_log.derive_source_label(cid) != "sillytavern":
            async with _get_memorize_lock(_memorize_lock_key(uid, soul_id)):
                state, _, _ = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=soul_id)
                _tokens, queued_memorize_payload = _prepare_auto_memorize(
                    cid, uid, soul_id, safe, state, history_full, dry_run=False,
                )
        if queued_memorize_payload is not None:
            forced_memorize_scheduled = (
                _schedule_auto_memorize(
                    queued_memorize_payload,
                    _auto_memorize_scope(cid, uid, soul_id, safe, history_full),
                )
                == "launched"
            )

        response_payload: dict[str, Any] = {
            "ok": True,
            "conversation_id": cid,
            "response": response_text,
            "response_target": response_target,
            "apimw": apimw_status,
            "final_turn_payload": {
                "system_prompt": turn_system_prompt,
                "user_prompt": turn_user_prompt,
                "memory_cache": memory_cache_before,
            },
            "retrieve_ms": retrieve_ms,
            "turn_ms": turn_ms,
            "reply_chars": len(response_text),
            "turn_prompt_chars": len(turn_user_prompt),
            "turn_system_chars": len(turn_system_prompt),
            "continuation_queued": continuation_queued,
        }
        if queued_response is not None:
            response_payload["queued_response"] = queued_response
        if generation_metadata:
            response_payload["generation_metadata"] = generation_metadata
        if trace_id:
            response_payload["trace_id"] = trace_id
        background_error = str((conversation_state_after or {}).get("last_background_error") or "").strip()
        if background_error:
            response_payload["background_error"] = background_error
        if include_debug:
            response_payload["state"] = conversation_state_after
            response_payload["path"] = str(conversation_state_path) if conversation_state_path is not None else None
            response_payload["annulment_memory_ids"] = annulment_memory_ids
            response_payload["turn_contract"] = turn_contract
            response_payload["dry_run"] = dry_run
            response_payload["forced_memorize"] = {
                "queued": forced_memorize_scheduled,
                "unmemorized_tokens": unmemorized_tokens,
                "min_chunk_tokens": _MIN_CHUNK_TOKENS,
            }

        _record_call(
            "conversation.turn",
            safe,
            ok=True,
            info={
                "conversationId": cid,
                "dryRun": dry_run,
                "apimw": apimw_status,
                "forcedMemorizeQueued": forced_memorize_scheduled,
                "unmemorizedTokens": unmemorized_tokens,
                "minChunkTokens": _MIN_CHUNK_TOKENS,
                "responseLen": len(str(response_payload.get("response") or "")),
            },
        )
        return response_payload
    except HTTPException:
        _record_call(
            "conversation.turn",
            payload,
            ok=False,
            info={"conversationId": cid or None},
            error="HTTPException",
        )
        raise
    except Exception as exc:
        _record_call(
            "conversation.turn",
            payload,
            ok=False,
            info={"conversationId": cid or None},
            error=f"{type(exc).__name__}: {exc}",
        )
        _raise_upstream_http_error(exc, op="conversation.turn")


@app.post("/conversation/{conversation_id}/turn/undo", operation_id="conversation_turn_undo")
async def conversation_turn_undo(
    conversation_id: str,
    payload: dict[str, Any] = Body(...),
):
    cid = _canonical_conversation_id(conversation_id)
    if not cid:
        raise HTTPException(status_code=400, detail="conversation_id is required")

    safe = _safe_payload(payload)
    scope = _extract_scope(safe)

    uid = str(scope.get("user_id") or "").strip()
    soul_id = str(scope.get("soul_id") or "").strip()
    if not uid or not soul_id:
        raise HTTPException(status_code=400, detail="user_id and soul_id required")

    state_lock = _get_memorize_lock(_memorize_lock_key(uid, soul_id))
    async with state_lock:
        conversation_state, _, db_path = _load_turn_state_and_soul_card(cid, user_id=uid, soul_id=soul_id)
        undo_snapshot = conversation_state.get("undo_snapshot")
        if not isinstance(undo_snapshot, dict):
            return {"status": "no_snapshot"}
        turn_id = safe.get("turn_id")
        if not isinstance(turn_id, str) or not turn_id or turn_id != undo_snapshot.get("turn_id"):
            return {"status": "snapshot_mismatch"}

        annulment_memory_ids = [
            str(value or "").strip()
            for value in undo_snapshot.get("annulment_memory_ids") or []
            if str(value or "").strip()
        ]
        current_intentions = _validate_intentions(conversation_state.get("intentions_active"))
        current_memory_cache = _normalize_memory_cache_impl(conversation_state.get("memory_cache"))
        restored_memory_cache = _restore_memory_cache_after_undo(
            current_memory_cache,
            undo_snapshot.get("memory_cache_entry"),
        )
        restored_intentions = _restore_intentions(
            current_intentions,
            undo_snapshot.get("annulled_intentions") or [],
        )
        con = _sqlite_connect(db_path)
        try:
            con.execute("BEGIN IMMEDIATE")
            _write_conversation_state(
                cid, soul_id=soul_id, user_id=uid, connection=con,
                updates={"memory_cache": restored_memory_cache,
                         "intentions_active": restored_intentions, "undo_snapshot": None},
            )
            _ensure_free_turn_followups_schema(con)
            con.execute("DELETE FROM free_turn_followups WHERE user_id = ? AND soul_id = ? "
                        "AND conversation_id = ? AND status = 'pending' "
                        "AND json_extract(payload_json, '$.turn_id') = ?", (uid, soul_id, cid, turn_id))
            con.commit()
        finally:
            con.close()
        cleanup_warning = None
        if annulment_memory_ids:
            cleanup_failures = []
            try:
                svc = _get_service_from_payload({"user": {"user_id": uid, "soul_id": soul_id}})
            except Exception as exc:
                cleanup_failures.extend(f"{memory_id}: {exc}" for memory_id in annulment_memory_ids)
                logger.error("conversation_turn_undo: cleanup service unavailable for %s", annulment_memory_ids, exc_info=True)
            else:
                for memory_id in annulment_memory_ids:
                    try:
                        svc.graph_delete_memory(memory_id, where={"user_id": uid, "soul_id": soul_id})
                    except MemoryCitationConflictError as exc:
                        cleanup_failures.append(f"{memory_id}: {exc}")
                        logger.warning(
                            "conversation_turn_undo: cited annulment reflection retained: %s",
                            memory_id,
                        )
                    except Exception as exc:
                        cleanup_failures.append(f"{memory_id}: {exc}")
                        logger.error(
                            "conversation_turn_undo: annulment reflection cleanup failed for %s",
                            memory_id,
                            exc_info=True,
                        )
            if cleanup_failures:
                cleanup_warning = "annulment reflection cleanup failed: " + "; ".join(cleanup_failures)
    result = {"status": "restored"}
    if cleanup_warning:
        result["cleanup_warning"] = cleanup_warning
    return result


@app.post("/integration/memu/turn", operation_id="memu_turn", tags=["mcp_tools"])
async def mcp_memu_turn(req: _mcp_tools.MemuTurnRequest):
    return await _mcp_tools.memu_turn_endpoint(
        req,
        conversation_retrieve=conversation_retrieve,
        conversation_turn=conversation_turn,
    )


@app.post("/integration/atomic/session_start", operation_id="atomic_session_start", tags=["integration"])
async def atomic_session_start(req: AtomicSessionStartRequest):
    uid = str(req.user_id or "").strip()
    soul_id = str(req.soul_id or "").strip()
    if not uid or not soul_id:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    _require_soul_active(uid, soul_id)

    raw_cid = str(req.conversation_id or "").strip()
    conversation_id = raw_cid or "chat:memory-surfer"
    if raw_cid and not raw_cid.startswith("chat:"):
        conversation_id = f"chat:atomic-{raw_cid}"
    if conversation_id.startswith("chat:atomic-"):
        _atomic_chat.require_sitting_idle(sys.modules[__name__], conversation_id, user_id=uid, soul_id=soul_id)
        state_row, _, _ = _load_turn_state_and_soul_card(conversation_id, user_id=uid, soul_id=soul_id)
        if state_row.get("atomic_native_session_id") and state_row.get("atomic_session_ended_at"):
            raise HTTPException(status_code=409, detail="This Atomic sitting has ended; start a new sitting")
        now_iso = datetime.now(UTC).isoformat()
        _write_conversation_state(
            conversation_id,
            soul_id=soul_id,
            user_id=uid,
            updates={
                "memorize_chat": True,
                "atomic_session_started_at": now_iso,
                "atomic_session_ended_at": None,
            },
        )
        _conversation_sources.persist_atomic_history_snapshot(
            storage_dir=_get_storage_dir(_CONFIG),
            user_id=uid,
            soul_id=soul_id,
            conversation_id=conversation_id,
            history=[],
            chat_name="Atomic",
        )

    message = str(req.message or "").strip()
    retrieve_payload: dict[str, Any] = {
        "user": {"user_id": uid, "soul_id": soul_id, "conversation_id": conversation_id},
        "build_atomic_snapshot": True,
        "_read_only_retrieve": True,
        "mental_health_addon": False,
        "debug": bool(req.debug),
        "chat_name": uid,
        "chat_type": "dm",
    }
    if message:
        retrieve_payload["message"] = message
        retrieve_payload["query"] = message
    if req.soul_card:
        retrieve_payload["soul_card"] = str(req.soul_card)

    retrieve_out = await conversation_retrieve(conversation_id, retrieve_payload)
    snapshot_text = str(retrieve_out.get("atomic_snapshot_text") or "").strip()
    if not snapshot_text:
        raise HTTPException(status_code=502, detail="conversation_retrieve returned empty atomic_snapshot_text")
    return {
        "ok": True,
        "conversation_id": conversation_id,
        "snapshot_text": snapshot_text,
        "retrieve_ms": retrieve_out.get("retrieve_ms"),
    }


def _atomic_transcript_rows(transcript: list[dict[str, Any]], *, user_id: str, soul_id: str) -> list[dict[str, Any]]:
    # Atomic excludes controls by saved identity; dialogue wording is not a control signal.
    rows: list[dict[str, Any]] = []
    for row in transcript or []:
        if not isinstance(row, dict):
            continue
        role = str(row.get("role") or "").strip().lower()
        if role == "system":
            continue
        if role == "tool":
            continue
        content = str(row.get("content") or row.get("message") or "").strip()
        if not role or not content:
            continue
        out = {
            "role": "assistant" if role == "soul" else role,
            "content": content,
            "name": str(row.get("name") or row.get("speaker") or "").strip(),
            "created_at": str(row.get("created_at") or row.get("received_at") or "").strip(),
        }
        if out["role"] == "assistant" and not out["name"]:
            out["name"] = soul_id
        elif out["role"] == "user" and not out["name"]:
            out["name"] = user_id
        rows.append(out)
    return rows


def _atomic_has_interchange(rows: list[dict[str, Any]]) -> bool:
    roles = {str(row.get("role") or "").strip().lower() for row in rows}
    return "user" in roles and "assistant" in roles


def _atomic_latest_created_at(rows: list[dict[str, Any]]) -> datetime | None:
    latest: datetime | None = None
    for row in rows:
        created_at = parse_iso_datetime(row.get("created_at") or row.get("received_at"))
        if created_at and (latest is None or created_at > latest):
            latest = created_at
    return latest


@app.post("/integration/atomic/session_end", operation_id="atomic_session_end", tags=["integration"])
async def atomic_session_end(req: AtomicSessionEndRequest):
    uid = str(req.user_id or "").strip()
    soul_id = str(req.soul_id or "").strip()
    conversation_id = str(req.conversation_id or "").strip()
    if not uid or not soul_id or not conversation_id:
        raise HTTPException(status_code=400, detail="user_id, soul_id, and conversation_id are required")
    if not conversation_id.startswith("chat:atomic-"):
        raise HTTPException(status_code=400, detail="conversation_id must start with chat:atomic-")

    _atomic_chat.require_sitting_idle(sys.modules[__name__], conversation_id, user_id=uid, soul_id=soul_id, closeout=True)
    rows = _atomic_transcript_rows(req.transcript, user_id=uid, soul_id=soul_id)
    state_row, _, _ = _load_turn_state_and_soul_card(conversation_id, user_id=uid, soul_id=soul_id)
    ended_at = parse_iso_datetime(state_row.get("atomic_session_ended_at"))
    latest_created_at = _atomic_latest_created_at(rows)
    if ended_at and (latest_created_at is None or latest_created_at <= ended_at):
        return {"ok": True, "status": "already_ended", "conversation_id": conversation_id}

    recap = str(req.activity_recap or "").strip()
    if _atomic_has_interchange(rows) and not recap:
        raise HTTPException(status_code=400, detail="activity_recap is required when session has user/soul interchange")

    _conversation_sources.persist_atomic_history_snapshot(
        storage_dir=_get_storage_dir(_CONFIG),
        user_id=uid,
        soul_id=soul_id,
        conversation_id=conversation_id,
        history=rows,
        chat_name="Atomic",
    )
    ended_dt = datetime.now(UTC)
    if latest_created_at and latest_created_at > ended_dt:
        ended_dt = latest_created_at
    ended_at = ended_dt.isoformat()
    db_path = _sqlite_current_path(uid, soul_id)
    if db_path is None:
        raise HTTPException(status_code=400, detail="soul_id is required")
    _sqlite_ensure_nonempty(db_path)
    con = _sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        _sqlite_ensure_conversation_state_schema(con)
        _activity_messages.ensure_activity_messages_schema(con)
        with con:
            if recap:
                _record_activity_message(
                    user_id=uid,
                    soul_id=soul_id,
                    recap=recap,
                    platform_name="Atomic",
                    connection=con,
                )
            _write_conversation_state(
                conversation_id,
                soul_id=soul_id,
                user_id=uid,
                updates={
                    "memorize_chat": True,
                    "atomic_session_ended_at": ended_at,
                },
                connection=con,
            )
    finally:
        con.close()
    return {
        "ok": True,
        "status": "ended",
        "conversation_id": conversation_id,
        "activity_recorded": bool(recap),
        "message_count": len(rows),
    }


def _atomic_chat_common_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        response_sentences = max(1, int(cfg.get("turn_response_sentences", 3)))
    except (TypeError, ValueError):
        response_sentences = 3
    debug_cfg = cfg.get("debug") if isinstance(cfg.get("debug"), dict) else {}
    return {
        "memu_response_sentences": response_sentences,
        "memu_log_prompts": bool(debug_cfg.get("log_prompts", False)),
    }


def _atomic_chat_settings_from_config(cfg: dict[str, Any]) -> dict[str, str]:
    capacity = (cfg.get("llm") or {}).get("context_window_tokens")
    if type(capacity) is not int or capacity <= 20000:
        raise HTTPException(status_code=409, detail="Set llm.context_window_tokens above 20000 to the usable allowance")
    profile = _default_llm_profiles_from_server_config(
        cfg, operation="other_reply"
    ).get("default", {})
    provider = str(profile.get("provider") or "").strip().lower()
    base_url = str(profile.get("base_url") or "").strip()
    api_key = str(profile.get("api_key") or "")
    chat_model = str(profile.get("chat_model") or "").strip()
    common_settings = _atomic_chat_common_settings(cfg)
    common = {
        "memu_response_sentences": str(common_settings["memu_response_sentences"]),
        "memu_log_prompts": "1" if common_settings["memu_log_prompts"] else "0",
    }
    if provider in {"openai", "openai_compat", "nanogpt"}:
        return common | {
            "provider": "openai_compat",
            "openai_compat_base_url": base_url,
            "openai_compat_api_key": api_key,
            "openai_compat_llm_model": chat_model,
            "openai_compat_context_length": str(capacity),
        }
    if provider == "ollama":
        return common | {
            "provider": "ollama",
            "ollama_host": base_url,
            "ollama_llm_model": chat_model,
            "ollama_context_length": str(capacity),
        }
    if provider == "openrouter":
        return common | {
            "provider": "openrouter",
            "openrouter_api_key": api_key,
            "chat_model": chat_model,
            "openrouter_context_length": str(capacity),
        }
    raise HTTPException(status_code=500, detail=f"Unsupported Atomic chat provider: {provider or '<empty>'}")


@app.get("/integration/atomic/chat_profile", operation_id="atomic_chat_profile", tags=["integration"])
async def atomic_chat_profile(user_id: str, soul_id: str):
    scope = _extract_scope(_safe_payload({"user": {"user_id": user_id, "soul_id": soul_id}})) or {}
    uid, sid = str(scope.get("user_id") or ""), str(scope.get("soul_id") or "")
    if not uid or not sid:
        raise HTTPException(status_code=400, detail="user_id and soul_id are required")
    _require_soul_active(uid, sid)
    if _CONFIG.get("claude_code") is True:
        profile = _atomic_chat.claude_chat_profile(_CONFIG)
        profile.pop("workspace_root")
        profile.pop("backend")
        return {"ok": True, "backend": "claude_code",
                "cli": profile | _atomic_chat_common_settings(_CONFIG)
                    | {"admission_error": _atomic_chat.native_admission_error()}}
    return {"ok": True, "backend": "api", "settings": _atomic_chat_settings_from_config(_CONFIG)}


@app.post("/integration/atomic/prompt_log", operation_id="atomic_prompt_log", tags=["integration"])
async def atomic_prompt_log(req: AtomicPromptLogRequest):
    if not _LOG_PROMPTS:
        return {"ok": True, "logged": False}
    cid = str(req.conversation_id or "").strip() or "-"
    model = str(req.model or "").strip() or "-"
    banner = "===== ATOMIC CHAT · prompt ".ljust(70, "=")
    lines = [
        "",
        "",
        "",
        banner,
        "",
        f"[PROMPT] op=atomic_chat conversation_id={cid} model={model}",
    ]
    for message in req.messages:
        role = str(message.get("role") or "-")
        content = message.get("content")
        lines.extend([
            "",
            f"role: {role}",
        ])
        if message.get("name") is not None:
            lines.append(f"name: {message['name']}")
        lines.extend(["content:", "" if content is None else str(content)])
        if message.get("tool_calls") is not None:
            lines.extend([
                "tool_calls:",
                json.dumps(message["tool_calls"], ensure_ascii=False, indent=2),
            ])
        if message.get("tool_call_id") is not None:
            lines.append(f"tool_call_id: {message['tool_call_id']}")
    _PROMPT_LOGGER.info("\n".join(lines))
    return {"ok": True, "logged": True}


@app.post("/integration/memu/retrieve", operation_id="memu_retrieve", tags=["mcp_tools"])
async def mcp_memu_retrieve(req: _mcp_tools.MemuRetrieveRequest):
    return await _mcp_tools.memu_retrieve_endpoint(
        req,
        retrieve=retrieve,
    )


@app.post("/integration/memu/sensory-search", operation_id="memu_sensory_search", tags=["mcp_tools"])
async def mcp_memu_sensory_search(req: _mcp_tools.MemuSensorySearchRequest):
    async def _search(query: str, scope: dict[str, str]) -> dict[str, Any]:
        _require_soul_active(scope["user_id"], scope["soul_id"])
        svc = _get_service_from_payload({"user": scope})
        return await svc.sensory_search(query, where=scope)

    return await _mcp_tools.memu_sensory_search_endpoint(req, search=_search)


@app.post("/integration/memu/memorize", operation_id="memu_memorize", tags=["mcp_tools"])
async def mcp_memu_memorize(req: _mcp_tools.MemuMemorizeRequest):
    async def _memorize_call(payload: dict[str, Any], force: bool) -> dict[str, Any]:
        background_tasks = BackgroundTasks()
        response = await memorize(payload, background_tasks, force)
        # Internal endpoint call: FastAPI response hooks do not execute, so launch
        # background tasks explicitly and return immediately (fire-and-forget).
        runner = asyncio.create_task(background_tasks())
        _BACKGROUND_TASKS.add(runner)
        runner.add_done_callback(_BACKGROUND_TASKS.discard)
        if isinstance(response, dict):
            return response
        if not isinstance(response, JSONResponse):
            logger.error("unexpected memorize response type: %s", type(response).__name__)
            return {"ok": False, "detail": "unexpected memorize response type"}
        try:
            parsed = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.exception("failed to parse memorize response body")
            return {"ok": False, "detail": "invalid memorize response"}
        if not isinstance(parsed, dict):
            logger.error("unexpected memorize response payload type: %s", type(parsed).__name__)
            return {"ok": False, "detail": "unexpected memorize response payload type"}
        return parsed

    return await _mcp_tools.memu_memorize_endpoint(
        req,
        memorize=_memorize_call,
    )


@app.post("/integration/memu/consolidate", operation_id="memu_consolidate", tags=["mcp_tools"])
async def mcp_memu_consolidate(req: _mcp_tools.MemuConsolidateRequest):
    return await _mcp_tools.memu_consolidate_endpoint(
        req,
        force_consolidation=force_consolidation,
    )


@app.post("/integration/whatsapp/outbounds/claim", operation_id="whatsapp_outbounds_claim", tags=["integration"])
async def whatsapp_outbounds_claim(payload: dict[str, Any] = Body(...)):
    return {
        "ok": True,
        "outbounds": _claim_whatsapp_outbounds(
            user_id=str(payload.get("user_id") or ""),
            soul_id=str(payload.get("soul_id") or ""),
            claimed_by=str(payload.get("claimed_by") or payload.get("claimer") or "hermes"),
            limit=int(payload.get("limit", 10)),
            claim_timeout_seconds=int(payload.get("claim_timeout_seconds", 300)),
        ),
    }


@app.post("/integration/whatsapp/outbounds/mark", operation_id="whatsapp_outbounds_mark", tags=["integration"])
async def whatsapp_outbounds_mark(payload: dict[str, Any] = Body(...)):
    row = _mark_whatsapp_outbound(
        user_id=str(payload.get("user_id") or ""),
        soul_id=str(payload.get("soul_id") or ""),
        outbound_id=str(payload.get("outbound_id") or payload.get("id") or ""),
        status=str(payload.get("status") or ""),
        claimed_at=str(payload.get("claimed_at") or ""),
        provider_message_id=str(payload.get("provider_message_id") or "").strip() or None,
        error=str(payload.get("error") or "").strip() or None,
    )
    return {"ok": True, "outbound": row}


# =============================================================================
# Optional MCP mount & static UI
# =============================================================================

_has_mcp = False
try:
    # fastapi_mcp currently triggers a pydantic v2.11+ deprecation warning
    # at import-time; keep runtime clean while preserving optional MCP mount.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The `__get_pydantic_core_schema__` method of the `BaseModel` class is deprecated.*",
            category=DeprecationWarning,
            module=r"pydantic\._internal\._generate_schema",
        )
        from fastapi_mcp import FastApiMCP

    mcp = FastApiMCP(
        app,
        include_operations=[
            "memu_turn",
            "memu_retrieve",
            "memu_sensory_search",
            "memu_memorize",
            "memu_consolidate",
        ],
    )
    http_path = str(_CONFIG.get("mcp", {}).get("http_path") or "/mcp")
    sse_path = str(_CONFIG.get("mcp", {}).get("sse_path") or "/sse")
    mcp.mount_http(mount_path=http_path)
    mcp.mount_sse(mount_path=sse_path)
    _has_mcp = True
except (ImportError, TypeError) as exc:
    _has_mcp = False
    _STARTUP_WARNINGS.append(f"MCP transport disabled: {exc}")
    logger.exception("MCP transport setup failed")


try:
    _BUNDLE_ROOT = Path(__file__).resolve().parents[2]
    _UI_DIST = _BUNDLE_ROOT / "memu-ui" / "dist"
    if _UI_DIST.exists():
        app.mount("/", StaticFiles(directory=str(_UI_DIST), html=True), name="ui")
except (ImportError, OSError):
    logger.debug("static UI mount skipped", exc_info=True)
