"""Free-turn continuation and follow-up helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta, tzinfo
from functools import partial
from pathlib import Path
from typing import Any

from app.services.conversation_id import canonical_conversation_id
from app.services.souls import list_souls
from app.services.turn_contract import _conversation_heading_from_conversation_id, render_anchor_context


def _build_free_turn_prompt(
    *,
    reason: str,
    continuation_index: int,
    origin_conversation_id: str,
) -> str:
    origin_label = _conversation_heading_from_conversation_id(origin_conversation_id)
    return "\n".join(
        [
            f"You chose continue_reason={reason!r} after the live turn from {origin_label}.",
            f"This is continuation turn {continuation_index} of 3.",
            "",
            "**schema reminder**",
            "{",
            '  "response_target": null | "private",',
            '  "rehearsal":"string",',
            '  "response":"string",',
            '  "working_thought": null | "string",',
            '  "activity_recap": null | "first-person activity recap",',
            '  "continue_reason": null | "short reason string",',
            '  "continue_at": null | "timestamp string",',
            '  "attachment": null | "absolute path string",',
            '  "annulments": null | [',
            '    {"intention_id":"string","status":"completed|deleted","note":"optional"}',
            "  ]",
            "}",
        ]
    )


def _attachment_workspace(config: Mapping[str, Any]) -> str | None:
    workspace = str(config.get("claude_code_workspace") or "").strip()
    return workspace or None


def _parse_free_turn_contract(
    raw: Any,
    *,
    config: Mapping[str, Any],
    parse_turn_contract: Callable[..., dict[str, Any]],
    logger: Any,
) -> dict[str, Any]:
    try:
        contract = parse_turn_contract(
            raw,
            allow_public_response=False,
            attachment_workspace=_attachment_workspace(config),
        )
    except (ValueError, json.JSONDecodeError):
        text = str(raw or "").strip()
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("No complete JSON object found")
            parsed = json.loads(text[start : end + 1])
        except (ValueError, json.JSONDecodeError):
            raise
        logger.warning("free_turn: Claude Code returned prose around JSON; extracted turn contract")
        contract = parse_turn_contract(
            json.dumps(parsed),
            allow_public_response=False,
            attachment_workspace=_attachment_workspace(config),
        )
    if str(contract.get("response_target") or "").strip().lower() != "private" and not str(
        contract.get("activity_recap") or ""
    ).strip():
        raise ValueError("free-turn requires private response or activity_recap")
    return contract


def _turn_generation_metadata(service: Any) -> dict[str, str]:
    if service._claude_code:
        model = str(service._claude_code_model or "").strip()
        return {"api": "claude_code", "model": model} if model else {"api": "claude_code"}

    default_profile = service.llm_profiles.profiles["default"]
    api = str(default_profile.provider or "").strip()
    model = str(default_profile.chat_model or "").strip()
    out: dict[str, str] = {}
    if api:
        out["api"] = api
    if model:
        out["model"] = model
    return out


def _queue_free_turn_reply(
    contract: dict[str, Any], *, user_id: str, soul_id: str, conversation_id: str,
    metadata: dict[str, Any], insert_whatsapp_outbound: Callable[..., str],
) -> str | None:
    target = str(contract.get("response_target") or "").strip().lower()
    response = str(contract.get("response") or "").strip()
    whatsapp = conversation_id.startswith("whatsapp:")
    media_path = str(contract.get("attachment") or "").strip() or None
    if media_path and not whatsapp:
        logging.getLogger(__name__).warning("free_turn: attachment dropped for non-WhatsApp conversation %s", conversation_id)
        media_path = None
    if target not in {"respond", "private"} or not (response or media_path):
        return None
    return insert_whatsapp_outbound(
        user_id=user_id, soul_id=soul_id, origin_conversation_id=conversation_id,
        target=target if whatsapp else "private", response_text=response,
        media_path=media_path, metadata=metadata,
    )


async def _run_free_turn_chain(
    *,
    marker: str,
    service: Any,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    session_id: str | None,
    initial_reason: str,
    initial_contract: dict[str, Any],
    safe_payload: dict[str, Any],
    soul_card: str | None,
    config: Mapping[str, Any],
    make_turn_system_prompt: Callable[..., str],
    parse_free_turn_contract: Callable[..., dict[str, Any]],
    record_activity_message: Callable[..., bool],
    activity_recap_from_contract: Callable[[dict[str, Any]], str],
    apply_annulments: Callable[..., Any],
    insert_whatsapp_outbound: Callable[..., str],
    schedule_free_turn_follow_up: Callable[..., str | None],
    clear_inflight: Callable[[set[str], str], None],
    free_turn_inflight: set[str],
    require_soul_active: Callable[[str, str], None],
    logger: Any,
    initial_context: str = "",
) -> None:
    reason = initial_reason
    try:
        free_turn_system_prompt = make_turn_system_prompt(
            soul_id,
            attachment_workspace=_attachment_workspace(config),
            anchor_context=render_anchor_context(
                service._get_database().memory_category_repo.list_anchor_categories(
                    {"user_id": user_id, "soul_id": soul_id}
                )
            ),
            soul_card=soul_card,
            response_sentences=int(config.get("turn_response_sentences", 3)),
            allow_public_response=False,
            include_activity_recap=True,
        )
        for continuation_index in range(1, 4):
            require_soul_active(user_id, soul_id)
            prompt = _build_free_turn_prompt(
                reason=reason,
                continuation_index=continuation_index,
                origin_conversation_id=conversation_id,
            )
            if session_id is None:
                prompt = "\n\n".join((initial_context, json.dumps(initial_contract, ensure_ascii=False), prompt))
                session_id = str(uuid.uuid4())
                session_args = {"session_id": session_id}
            else:
                session_args = {"resume_session_id": session_id}
            raw = await service.chat(
                prompt,
                system_prompt=free_turn_system_prompt,
                response_format={"type": "json_object"},
                op="free_turn",
                step=f"continue_{continuation_index}",
                **session_args,
            )
            contract = parse_free_turn_contract(raw)
            record_activity_message(
                user_id=user_id,
                soul_id=soul_id,
                recap=activity_recap_from_contract(contract),
            )
            # Queue the reply before fallible intention bookkeeping.
            out_id = _queue_free_turn_reply(
                contract, user_id=user_id, soul_id=soul_id, conversation_id=conversation_id,
                metadata={"reason": reason, "continuation_index": continuation_index, "source": "free_turn"},
                insert_whatsapp_outbound=insert_whatsapp_outbound,
            )
            if out_id:
                logger.info("free_turn: queued WhatsApp outbound %s", out_id)
            annulments = contract["annulments"]
            if annulments:
                await apply_annulments(
                    service=service,
                    user_id=user_id,
                    soul_id=soul_id,
                    conversation_id=conversation_id,
                    annulments=annulments,
                )
            cache_entry = str(contract.get("cache_entry") or "").strip()
            if cache_entry:
                logger.info("free_turn: cache_entry intentionally ignored for continuation state")
            next_reason = str(contract.get("continue_reason") or "").strip()
            next_continue_at = str(contract.get("continue_at") or "").strip()
            if not next_reason:
                return
            if next_continue_at:
                schedule_free_turn_follow_up(
                    user_id=user_id,
                    soul_id=soul_id,
                    conversation_id=conversation_id,
                    continue_at=next_continue_at,
                    continue_reason=next_reason,
                    safe_payload=safe_payload,
                )
                return
            reason = next_reason
    except Exception:
        logger.exception("free_turn: continuation chain failed for %s", marker)
    finally:
        clear_inflight(free_turn_inflight, marker)


def _queue_free_turn_chain(
    *,
    service: Any,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    session_id: str | None,
    initial_reason: str,
    initial_contract: dict[str, Any],
    safe_payload: dict[str, Any],
    soul_card: str | None,
    mark_inflight: Callable[[set[str], str], bool],
    free_turn_inflight: set[str],
    background_tasks: set[asyncio.Task],
    run_free_turn_chain: Callable[..., Any],
    logger: Any,
    initial_context: str = "",
) -> bool:
    marker = f"{user_id}::{soul_id}"
    if not mark_inflight(free_turn_inflight, marker):
        logger.info("free_turn: continuation skipped because one is already running for %s", marker)
        return False
    task = asyncio.create_task(
        run_free_turn_chain(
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
        )
    )
    background_tasks.add(task)

    def _on_done(done_task: asyncio.Task) -> None:
        background_tasks.discard(done_task)

    task.add_done_callback(_on_done)
    return True


def _ensure_free_turn_followups_schema(con: sqlite3.Connection) -> None:
    con.execute(
        """
CREATE TABLE IF NOT EXISTS free_turn_followups (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    soul_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    follow_up_at TEXT NOT NULL,
    due_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    claimed_at TEXT,
    completed_at TEXT,
    failed_at TEXT,
    last_error TEXT,
    payload_json TEXT NOT NULL
)
"""
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_free_turn_followups_due "
        "ON free_turn_followups(status, due_at)"
    )


def _free_turn_followup_row(row: sqlite3.Row, *, json_from_db: Callable[[Any], Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "soul_id": row["soul_id"],
        "conversation_id": row["conversation_id"],
        "follow_up_at": row["follow_up_at"],
        "due_at": row["due_at"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "claimed_at": row["claimed_at"],
        "completed_at": row["completed_at"],
        "failed_at": row["failed_at"],
        "last_error": row["last_error"],
        "payload": json_from_db(row["payload_json"]) or {},
    }


def _parse_free_turn_follow_up_at(raw: str, *, server_timezone: Callable[[], tzinfo]) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=server_timezone())
        return dt.astimezone(UTC)
    except ValueError:
        pass

    zone = server_timezone()
    candidates = [text, text.rsplit(" ", 1)[0]]
    for candidate in candidates:
        for fmt in ("%A, %B %d, %Y %H:%M", "%B %d, %Y %H:%M"):
            try:
                dt = datetime.strptime(candidate, fmt)
            except ValueError:
                continue
            return dt.replace(tzinfo=zone).astimezone(UTC)
    return None


def _free_turn_followup_payload(safe: dict[str, Any]) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key in (
        "user_name",
        "chat_name",
        "chat_type",
        "memorize_chat",
        "allow_public_response",
    ):
        if key in safe:
            kept[key] = safe[key]
    return kept


def _schedule_free_turn_follow_up(
    *,
    user_id: str,
    soul_id: str,
    conversation_id: str,
    continue_at: str,
    continue_reason: str,
    safe_payload: dict[str, Any],
    parse_free_turn_follow_up_at: Callable[[str], datetime | None],
    sqlite_current_path: Callable[[str | None, str | None], Path | None],
    sqlite_ensure_nonempty: Callable[[Path], None],
    sqlite_connect: Callable[[Path], sqlite3.Connection],
    json_to_db: Callable[[Any], str],
    logger: Any,
    turn_id: str | None = None,
) -> str | None:
    conversation_id = canonical_conversation_id(conversation_id)
    reason = str(continue_reason or "").strip()
    if not reason:
        logger.warning("free_turn: follow_up ignored because continue_reason is missing")
        return None
    due_at = parse_free_turn_follow_up_at(continue_at)
    if due_at is None:
        logger.warning("free_turn: invalid continue_at ignored: %r", continue_at)
        return None
    db_path = sqlite_current_path(user_id, soul_id)
    if db_path is None:
        logger.warning("free_turn: follow_up ignored because sqlite path is unavailable")
        return None
    sqlite_ensure_nonempty(db_path)
    now_iso = datetime.now(UTC).isoformat()
    followup_id = f"wafup_{uuid.uuid4().hex}"
    payload = _free_turn_followup_payload(safe_payload)
    if turn_id:
        payload["turn_id"] = turn_id
    payload["follow_up_reason"] = reason
    con = sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        _ensure_free_turn_followups_schema(con)
        con.execute(
            """
INSERT INTO free_turn_followups (
    id, user_id, soul_id, conversation_id, follow_up_at, due_at,
    status, created_at, updated_at, payload_json
) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
""",
            (
                followup_id,
                user_id,
                soul_id,
                conversation_id,
                continue_at,
                due_at.isoformat(),
                now_iso,
                now_iso,
                json_to_db(payload),
            ),
        )
        con.commit()
    finally:
        con.close()
    logger.info("free_turn: scheduled follow_up %s due_at=%s", followup_id, due_at.isoformat())
    return followup_id


def _free_turn_followup_db_paths(
    *,
    storage_status: Mapping[str, Any],
    config: Mapping[str, Any],
    sqlite_dir_from_cfg: Callable[..., Path],
) -> list[Path]:
    base_dsn = str(storage_status.get("dsn") or "")
    sqlite_dir = sqlite_dir_from_cfg(config, fallback_dsn=base_dsn)
    # Keep the injected directory and runtime base DSN while sharing Soul exclusions.
    discovery_config = {**config, "storage": {
        "sqlite_dir": str(sqlite_dir), "metadata_store": {"dsn": base_dsn},
    }}
    return [sqlite_dir / f"{soul_id}.db" for soul_id in list_souls(discovery_config)]


def _claim_due_free_turn_followups(
    db_path: Path,
    *,
    now: datetime,
    json_from_db: Callable[[Any], Any],
    sqlite_connect: Callable[..., sqlite3.Connection],
    sqlite_has_rows_quietly: Callable[..., bool],
    limit: int = 5,
    claim_timeout_seconds: int = 7200,
) -> list[dict[str, Any]]:
    claimed: list[dict[str, Any]] = []
    now_iso = now.astimezone(UTC).isoformat()
    stale_before = (now.astimezone(UTC) - timedelta(seconds=max(1, int(claim_timeout_seconds)))).isoformat()
    if not sqlite_has_rows_quietly(
        db_path,
        table="free_turn_followups",
        where_sql="(status = 'pending' AND due_at <= ?) OR (status = 'running' AND claimed_at < ?)",
        params=(now_iso, stale_before),
    ):
        return []
    con = sqlite_connect(db_path, mode="rw")
    try:
        con.row_factory = sqlite3.Row
        table = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'free_turn_followups'"
        ).fetchone()
        if table is None:
            return []
        rows = con.execute(
            """
SELECT id
FROM free_turn_followups
WHERE (status = 'pending' AND due_at <= ?)
   OR (status = 'running' AND claimed_at < ?)
ORDER BY due_at ASC
LIMIT ?
""",
            (now_iso, stale_before, max(1, min(20, int(limit)))),
        ).fetchall()
        for row in rows:
            followup_id = str(row["id"])
            cur = con.execute(
                """
UPDATE free_turn_followups
SET status = 'running', claimed_at = ?, updated_at = ?
WHERE id = ?
  AND ((status = 'pending' AND due_at <= ?) OR (status = 'running' AND claimed_at < ?))
""",
                (now_iso, now_iso, followup_id, now_iso, stale_before),
            )
            if cur.rowcount != 1:
                continue
            claimed_row = con.execute(
                "SELECT * FROM free_turn_followups WHERE id = ? LIMIT 1",
                (followup_id,),
            ).fetchone()
            if claimed_row is not None:
                claimed.append(_free_turn_followup_row(claimed_row, json_from_db=json_from_db))
        con.commit()
    finally:
        con.close()
    return claimed


def _reset_interrupted_free_turn_followups(
    db_path: Path, *, sqlite_connect: Callable[..., sqlite3.Connection],
    sqlite_has_rows_quietly: Callable[..., bool],
) -> None:
    if not sqlite_has_rows_quietly(db_path, table="free_turn_followups", where_sql="status = 'running'", params=()):
        return
    con = sqlite_connect(db_path, mode="rw")
    try:
        now = datetime.now(UTC).isoformat()
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='whatsapp_pending_outbounds'").fetchone():
            con.execute(
                "UPDATE free_turn_followups SET status = 'completed', completed_at = ?, updated_at = ? "
                "WHERE status = 'running' AND EXISTS (SELECT 1 FROM whatsapp_pending_outbounds AS outbound "
                "WHERE outbound.user_id = free_turn_followups.user_id AND outbound.soul_id = free_turn_followups.soul_id "
                "AND json_extract(outbound.metadata_json, '$.followup_id') = free_turn_followups.id)",
                (now, now),
            )
        con.execute("UPDATE free_turn_followups SET status = 'pending', claimed_at = NULL, updated_at = ? "
                    "WHERE status = 'running'", (now,))
        con.commit()
    finally:
        con.close()


def _mark_free_turn_followup(
    db_path: Path,
    followup_id: str,
    *,
    status: str,
    sqlite_connect: Callable[[Path], sqlite3.Connection],
    error: str | None = None,
    connection: sqlite3.Connection | None = None,
) -> None:
    final_status = str(status or "").strip().lower()
    if final_status not in {"completed", "failed"}:
        raise ValueError("followup status must be completed|failed")
    now_iso = datetime.now(UTC).isoformat()
    completed_at = now_iso if final_status == "completed" else None
    failed_at = now_iso if final_status == "failed" else None
    con = connection if connection is not None else sqlite_connect(db_path)
    try:
        con.execute(
            """
UPDATE free_turn_followups
SET status = CASE WHEN status = 'completed' THEN status ELSE ? END,
    updated_at = ?, completed_at = COALESCE(completed_at, ?),
    failed_at = CASE WHEN status = 'completed' THEN NULL ELSE ? END, last_error = ?
WHERE id = ? AND status IN ('running', 'completed')
""",
            (
                final_status,
                now_iso,
                completed_at,
                failed_at,
                str(error or "").strip() or None,
                followup_id,
            ),
        )
        if connection is None:
            con.commit()
    finally:
        if connection is None:
            con.close()


async def _run_free_turn_followup(
    row: dict[str, Any],
    db_path: Path,
    *,
    mark_inflight: Callable[[set[str], str], bool],
    free_turn_follow_up_inflight: set[str],
    conversation_retrieve: Callable[..., Any],
    conversation_turn: Callable[..., Any],
    build_prompt_override_payload: Callable[[dict[str, Any]], dict[str, Any]],
    insert_whatsapp_outbound: Callable[..., str],
    mark_free_turn_followup: Callable[..., None],
    clear_inflight: Callable[[set[str], str], None],
    require_owner: Callable[[str], str],
    logger: Any,
    sqlite_connect: Callable[..., sqlite3.Connection],
) -> None:
    followup_id = str(row.get("id") or "").strip()
    marker = f"followup::{followup_id}"
    if not mark_inflight(free_turn_follow_up_inflight, marker):
        return
    try:
        payload = dict(row["payload"]) if isinstance(row.get("payload"), dict) else {}
        payload.pop("soul_card", None)
        user_id = str(row.get("user_id") or "").strip()
        require_owner(user_id)
        soul_id = str(row.get("soul_id") or "").strip()
        conversation_id = str(row.get("conversation_id") or "").strip()
        user_scope = {"user_id": user_id, "soul_id": soul_id, "conversation_id": conversation_id}
        continue_reason = str(payload.get("follow_up_reason") or "").strip()
        trace_id = uuid.uuid4().hex
        message = (
            f"Scheduled follow-up due now. You asked to wake at {row.get('follow_up_at')}. "
            f"Reason you gave: {continue_reason}. "
            "Use fresh memory and current chat history, then decide whether to send a WhatsApp message."
        )
        retrieve_payload = {
            **payload,
            "user": user_scope,
            "self_turn_directive": message,
            "self_turn_label": "Scheduled wake",
            "history": [],
            "build_turn_prompt": True,
            "load_source_history": conversation_id.startswith("whatsapp:"),
            "is_live_turn": False,
            "trace_id": trace_id,
        }
        retrieve_out = await conversation_retrieve(conversation_id, retrieve_payload)
        prompt_override_payload = build_prompt_override_payload(retrieve_out)
        if not str(prompt_override_payload.get("user_prompt") or "").strip():
            raise RuntimeError("conversation_retrieve returned empty turn_user_prompt")
        load_source_history = conversation_id.startswith("whatsapp:")
        turn_history = [] if load_source_history else (
            retrieve_out.get("turn_history") if isinstance(retrieve_out.get("turn_history"), list) else []
        )
        turn_payload = {
            **payload,
            "user": user_scope,
            "self_turn_directive": message,
            "self_turn_label": "Scheduled wake",
            "history": turn_history,
            "prompt_override_payload": prompt_override_payload,
            "load_source_history": load_source_history,
            "is_live_turn": False,
            "trace_id": trace_id,
        }
        def publish_reply(contract: dict[str, Any]) -> None:
            con = sqlite_connect(db_path, mode="rw")
            try:
                con.execute("BEGIN IMMEDIATE")
                _queue_free_turn_reply(
                    contract, user_id=user_id, soul_id=soul_id, conversation_id=conversation_id,
                    insert_whatsapp_outbound=partial(insert_whatsapp_outbound, connection=con),
                    metadata={
                        "source": "free_turn_follow_up",
                        "followup_id": followup_id,
                        "requested_target": str(contract.get("response_target") or "").strip().lower(),
                    },
                )
                mark_free_turn_followup(db_path, followup_id, status="completed", connection=con)
                con.commit()
            finally:
                con.close()

        await conversation_turn(conversation_id, turn_payload, publish_reply=publish_reply)
    except Exception as exc:
        logger.exception("free_turn: follow_up failed id=%s", followup_id)
        mark_free_turn_followup(db_path, followup_id, status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        clear_inflight(free_turn_follow_up_inflight, marker)


async def _run_due_free_turn_followups_once(
    *,
    free_turn_followup_db_paths: Callable[[], list[Path]],
    claim_due_free_turn_followups: Callable[..., list[dict[str, Any]]],
    run_free_turn_followup: Callable[[dict[str, Any], Path], Any],
) -> int:
    count = 0
    for db_path in free_turn_followup_db_paths():
        for _ in range(5):
            rows = claim_due_free_turn_followups(db_path, now=datetime.now(UTC), limit=1)
            if not rows:
                break
            row = rows[0]
            count += 1
            await run_free_turn_followup(row, db_path)
    return count


async def _free_turn_followup_scheduler(
    *,
    run_due_free_turn_followups_once: Callable[[], Any],
    logger: Any,
) -> None:
    while True:
        try:
            await run_due_free_turn_followups_once()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("free_turn: follow_up scheduler pass failed")
        await asyncio.sleep(30)
