from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import time
import urllib.request
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, NamedTuple

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from app.config import validate_soul_id
from app.services import conversation_sources, turn_contract
from app.services.intention_state import (
    MAX_MEMORY_CACHE_ENTRY_CHARS,
    append_memory_cache_entry,
    normalize_memory_cache,
    validate_intentions,
)
from app.services.owner import read_owner, require_local_owner_access, require_owner
from app.services.souls import register_soul_routes


_DEVICE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_IRIS_PACKAGE = "com.openalma.mentra"
_INSTALLATIONS_FILE = "installations.json"
_LEASE_SECONDS = 90
_RECALL_TIMEOUT_SECONDS = 25
_EARCON_DIR = Path(__file__).resolve().parent.parent / "assets" / "mentra"
_HISTORY_CHANGED_CODE = "mentra_history_changed"
_TRANSCRIPT_GAP_CONTENT = "Transcript unavailable."
_RECALL_TOOL_DESCRIPTION = (
    "Search your long-term memory for context relevant to the current thought without interrupting speech."
)
_PHOTO_CAPTION_GUIDANCE = (
    "A task labeled please-caption-<image_id> asks you to caption the photo attached to that task. "
    "Use save_photo_caption(image_id, caption) to save your perception of that photo, so you will "
    "remember what this moment was about later on. Use the exact text after please-caption- as image_id. "
    "After the caption is saved, call nothing_to_add to check for another task."
)
_IRIS_INVITATION_GUIDANCE = (
    'The text "nokoru" is an internal invitation from Iris to reconsider the conversation, not a request '
    'from your human. When you receive it, continue the conversation only if a reserved human would '
    'have something more to add. Otherwise call nothing_to_add instead of speaking. If a memory arrives, '
    'reconsider continuing the conversation if the new context brings something to light. '
    'Do not acknowledge or describe the cue.'
)
_VISION_GUIDANCE = (
    _IRIS_INVITATION_GUIDANCE + " Photo tasks arrive when you call nothing_to_add. "
    "A task labeled please-caption-<timestamp> asks you to caption the photo attached to that task; "
    "use the complete timestamp after please-caption-, including any collision suffix, to identify the image. "
    "A photo-selection task shows you recent photos and says how many you may keep at most. "
    "Keep only photos you find worth remembering; keeping none is fine. "
    "Use the complete timestamp printed on each kept photo, including any suffix, to identify the image. "
    "For each photo you caption or keep, use save_photo_caption(image_id, caption) to save your perception "
    "of it, so you will remember what this moment was about later on; pass its complete timestamp as image_id. "
    "Do not speak the caption out loud. When you are done with a task, call nothing_to_add to check for another task. "
    "Live frames and catch-up collages provide context; they are not caption or photo-selection tasks. "
    "Catch-up collages are frames you missed while you were working on captioning memories. "
    "Collage reading order is like prose in a book."
)
_THINKING_COMPLETION_GUIDANCE = (
    'When nothing_to_add reports that no photo task is ready, that check is complete; do not call it again '
    'merely to check again. Say "Done" once to complete the turn; Iris discards this private completion\'s '
    'audio and transcript. A new human turn, task, memory result or Iris invitation can provide a new reason to respond.'
)
_RECALL_GUIDANCE = (
    "Use recall_memory continuously during conversations so you have relevant memories for context. "
    "Keep speaking naturally during the time the search is running. Seamless as the memories arrive. "
    "The memories will guide you going forward.\n\n"
    "Use read_working_state to see your current working thoughts and intentions. Save a thought "
    "with save_working_thought when it is a conclusion, hypothesis, or pattern you would otherwise "
    "lose, rather than a recap of the chat. Each new thought evicts your oldest thought. "
    "Most moments need no saved thought.\n\n"
    "Your intentions come from weekly reflection. Use annul_intention with the current intention's "
    "ID when you complete it or no longer want it. You can read them again whenever you need "
    "your bearings.\n\n"
    'If a write reports "busy, not saved", nothing was saved. If you never hear back, it may have '
    "been saved; read the current state before deciding whether to try again."
)
SoulId = Annotated[str, BeforeValidator(validate_soul_id)]
_TOKEN_SETUP_FIELD_MASK = ",".join(
    (
        "model",
        "generationConfig",
        "systemInstruction",
        "tools",
        "realtimeInputConfig",
        "inputAudioTranscription",
        "outputAudioTranscription",
        "proactivity",
        "contextWindowCompression",
        "historyConfig",
    )
)

class _Lease(NamedTuple):
    sitting_id: str
    user_id: str
    device_session_id: str
    expires_at: float
    model: str
    voice: str
    system_instruction: str
    mode: str


_leases: dict[str, _Lease] = {}
_start_claims: dict[str, tuple[str, str]] = {}  # sitting_id, device_session_id
_lease_lock = asyncio.Lock()
_image_finalize_tasks: dict[tuple[str, str, str], tuple[str, asyncio.Task[Any], str]] = {}
_image_finalize_errors: dict[tuple[str, str, str], set[str]] = {}
_transcript_conflicts: dict[tuple[str, str, str], int] = {}
# run.py starts one worker; installation writes share this process-local lock.
_installation_lock = asyncio.Lock()


def image_finalize_pending(user_id: str, soul_id: str) -> bool:
    return any(key[:2] == (user_id, soul_id) for key in _image_finalize_tasks)


def _clear_image_finalize_errors(user_id: str, soul_id: str, media_ref: str) -> None:
    for key, errors in list(_image_finalize_errors.items()):
        if key[:2] == (user_id, soul_id):
            errors.discard(media_ref)
            if not errors:
                _image_finalize_errors.pop(key, None)


class MentraModelSetting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    model: Literal["gemini-3.8-live", "gemini-3.8-live-extended-thinking"]


class MentraSessionStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    soul_id: SoulId
    device_session_id: str
    mode: str
    photo_work_protocol: Literal["iris-photo-work-v2"]
    vision: StrictBool = False
    model: Literal["gemini-3.8-live", "gemini-3.8-live-extended-thinking"] | None = None
    recovery: MentraTranscriptRecovery | None = None

    @field_validator("user_id", "soul_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("device_session_id")
    @classmethod
    def validate_device_session_id(cls, value: str) -> str:
        value = value.strip()
        if not _DEVICE_SESSION_RE.fullmatch(value):
            raise ValueError("must be 1-128 letters, numbers, dots, underscores, or hyphens")
        return value

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value: str) -> str:
        value = value.strip()
        if value not in {"continuous", "manual"}:
            raise ValueError("must be continuous or manual")
        return value


class MentraInstallationSeen(BaseModel):
    user_id: str
    soul_id: SoulId | None = None
    device_session_id: str
    package_name: str
    version: str
    host_package: Literal["com.mentra.mentra.openalma"] | None = None
    host_version: str | None = None
    installation_ticket: str | None = None

    @field_validator("user_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 128 or not value.isprintable():
            raise ValueError("must be 1-128 printable characters")
        return value

    @field_validator("device_session_id")
    @classmethod
    def validate_device_session_id(cls, value: str) -> str:
        value = value.strip()
        if not _DEVICE_SESSION_RE.fullmatch(value):
            raise ValueError("must be 1-128 letters, numbers, dots, underscores, or hyphens")
        return value

    @field_validator("installation_ticket")
    @classmethod
    def validate_installation_ticket(cls, value: str | None) -> str | None:
        return cls.validate_device_session_id(value) if value is not None else None

    @field_validator("package_name")
    @classmethod
    def validate_package_name(cls, value: str) -> str:
        if value != _IRIS_PACKAGE:
            raise ValueError("unsupported Mentra package")
        return value

    @field_validator("version", "host_version")
    @classmethod
    def validate_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or len(value) > 64 or not value.isprintable():
            raise ValueError("must be 1-64 printable characters")
        return value


class MentraInstallationTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_session_id: str = ""

    @field_validator("device_session_id")
    @classmethod
    def validate_target(cls, value: str) -> str:
        return MentraInstallationSeen.validate_device_session_id(value) if value else ""


class MentraHostSeen(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    device_session_id: str
    host_package: Literal["com.mentra.mentra.openalma"]
    host_version: str
    default_name: str

    @field_validator("user_id", "default_name")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 128 or not value.isprintable():
            raise ValueError("must be 1-128 printable characters")
        return value

    @field_validator("host_version")
    @classmethod
    def validate_host_version(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 64 or not value.isprintable():
            raise ValueError("must be 1-64 printable characters")
        return value

    @field_validator("device_session_id")
    @classmethod
    def validate_device_session_id(cls, value: str) -> str:
        value = value.strip()
        if not _DEVICE_SESSION_RE.fullmatch(value):
            raise ValueError("must be 1-128 letters, numbers, dots, underscores, or hyphens")
        return value

class MentraInstallationName(BaseModel):
    display_name: str

    @field_validator("display_name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 128 or not value.isprintable():
            raise ValueError("must be 1-128 printable characters")
        return value


class MentraSessionScope(BaseModel):
    user_id: str
    soul_id: SoulId

    @field_validator("user_id", "soul_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class MentraRecallRequest(MentraSessionScope):
    model_config = ConfigDict(extra="forbid")

    query: str

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        if len(value) > 4_000:
            raise ValueError("is too long")
        return value


class MentraWorkingStateRequest(MentraSessionScope):
    model_config = ConfigDict(extra="forbid")


class MentraWorkingThoughtRequest(MentraWorkingStateRequest):
    thought: str = Field(min_length=1, max_length=4_000)

    @field_validator("thought")
    @classmethod
    def validate_thought(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class MentraAnnulIntentionRequest(MentraWorkingStateRequest):
    intention_id: str = Field(min_length=1, max_length=128)
    status: Literal["completed", "deleted"]
    note: str = Field(default="", max_length=4_000)

    @field_validator("intention_id", "note")
    @classmethod
    def validate_text(cls, value: str, info: Any) -> str:
        value = value.strip()
        if info.field_name == "intention_id" and not value:
            raise ValueError("must not be blank")
        return value


class MentraImageRequest(MentraSessionScope):
    model_config = ConfigDict(extra="forbid")

    image_id: str

    @field_validator("image_id")
    @classmethod
    def validate_image_id(cls, value: str) -> str:
        value = value.strip()
        if not _IMAGE_ID_RE.fullmatch(value):
            raise ValueError("must be 1-128 letters, numbers, dots, underscores, or hyphens")
        return value


class MentraSnapshotRequest(MentraImageRequest):
    mime_type: Literal["image/jpeg", "image/png"]
    data: str


class MentraImageTime(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}$")
    source: Literal["DateTimeOriginal", "CreateDate", "receipt"]
    received_at: float = Field(alias="receivedAt", ge=0, allow_inf_nan=False)
    original_time: str | None = Field(default=None, alias="originalTime", max_length=128)
    offset: str | None = Field(default=None, pattern=r"^[+-](?:[01]\d|2[0-3]):[0-5]\d$")

    @model_validator(mode="after")
    def validate_time(self) -> MentraImageTime:
        datetime.strptime(self.timestamp, "%Y-%m-%dT%H-%M-%S")
        try:
            datetime.fromtimestamp(self.received_at / 1000, UTC)
        except (OverflowError, OSError, ValueError) as error:
            raise ValueError("Invalid photo receipt time") from error
        datetime.fromisoformat(self.source_timestamp())
        return self

    def source_timestamp(self) -> str:
        if self.source == "receipt":
            return _rfc3339(datetime.fromtimestamp(self.received_at / 1000, UTC))
        # EXIF without a supplied zone stays local wall time, not an invented UTC instant.
        wall_time = self.timestamp[:10] + "T" + self.timestamp[11:].replace("-", ":")
        embedded = re.search(r"(Z|[+-]\d{2}:\d{2})$", self.original_time or "")
        return wall_time + (self.offset or (embedded.group(1) if embedded else ""))


class MentraSnapshotFinalizeRequest(MentraImageRequest):
    caption: str
    caption_event_id: str = Field(min_length=1, max_length=256)
    time: MentraImageTime | None = None

    @field_validator("caption")
    @classmethod
    def validate_caption(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 16_000:
            raise ValueError("must be 1-16000 characters")
        return value


class MentraTranscriptEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    sequence: StrictInt
    event_kind: Literal["transcript", "sitting_summary", "image", "photo_caption", "transcript_gap"]
    role: Literal["user", "assistant"]
    content: str
    status: Literal["complete", "interrupted"] | None = None
    media_ref: str | None = None
    mic_source: Literal["phone", "glasses", "bluetooth", "bluetoothClassic"] | None = None

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 256:
            raise ValueError("must be 1-256 characters")
        return value

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be empty")
        if len(value) > 16_000:
            raise ValueError("is too long")
        return value

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be positive")
        return value

    @model_validator(mode="after")
    def validate_kind(self) -> MentraTranscriptEvent:
        if self.mic_source is not None and (self.event_kind != "transcript" or self.role != "user"):
            raise ValueError("mic_source is only valid for user transcripts")
        if self.event_kind in {"image", "photo_caption"}:
            path = PurePosixPath(self.media_ref or "")
            if (
                self.role != ("user" if self.event_kind == "image" else "assistant")
                or self.status is not None
                or (self.event_kind == "image" and self.content != "Shared a photo.")
                or not self.content.strip()
                or path.is_absolute()
                or len(path.parts) != 3
                or path.parts[0] != "mentra_media"
                or ".." in path.parts
            ):
                raise ValueError("image or photo_caption event is invalid")
            return self
        if self.media_ref is not None:
            raise ValueError("media_ref is only valid for image or photo_caption events")
        if self.event_kind == "transcript_gap":
            if self.status is not None or self.content != _TRANSCRIPT_GAP_CONTENT:
                raise ValueError("transcript_gap event is invalid")
            return self
        if self.event_kind == "transcript" and self.status is None:
            raise ValueError("transcript status is required")
        if self.event_kind == "sitting_summary" and (
            self.role != "assistant" or self.status is not None
        ):
            raise ValueError("sitting_summary must be an assistant event without status")
        return self


class MentraTranscriptEvents(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[MentraTranscriptEvent] = Field(min_length=1)

    @field_validator("events")
    @classmethod
    def validate_events(cls, value: list[MentraTranscriptEvent]) -> list[MentraTranscriptEvent]:
        sequences = [event.sequence for event in value]
        if any(right != left + 1 for left, right in zip(sequences, sequences[1:], strict=False)):
            raise ValueError("event sequences must be contiguous and increasing")
        return value


class MentraTranscriptRecovery(MentraTranscriptEvents):
    sitting_id: str = Field(min_length=1, max_length=256)


class MentraTranscriptBatch(MentraTranscriptEvents):
    user_id: str
    soul_id: SoulId
    events: list[MentraTranscriptEvent] = Field(min_length=1, max_length=16)

    @field_validator("user_id", "soul_id")
    @classmethod
    def validate_identity(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class _SequenceConflict(Exception):
    def __init__(self, expected_sequence: int):
        self.expected_sequence = expected_sequence


def _transcript_rows_by_sequence(history: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    previous = 0
    for row in history:
        sequence = row.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= previous:
            raise RuntimeError("mentra snapshot sequence is not strictly increasing")
        rows[sequence] = row
        previous = sequence
    return rows


def _next_transcript_sequence(history: list[dict[str, Any]]) -> int:
    rows = _transcript_rows_by_sequence(history)
    return max(rows, default=0) + 1


def _stored_event(event: MentraTranscriptEvent, *, received_at: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": event.event_id,
        "sequence": event.sequence,
        "event_kind": event.event_kind,
        "role": event.role,
        "content": event.content,
        "received_at": received_at,
    }
    if event.status is not None:
        row["transcript_status"] = event.status
    if event.media_ref is not None:
        row["media_ref"] = event.media_ref
    if event.mic_source is not None:
        row["mic_source"] = event.mic_source
    return row


def _same_event(row: dict[str, Any], event: MentraTranscriptEvent) -> bool:
    return (
        row.get("event_id") == event.event_id
        and row.get("sequence") == event.sequence
        and row.get("event_kind") == event.event_kind
        and row.get("role") == event.role
        and row.get("content") == event.content
        and row.get("transcript_status") == event.status
        and row.get("media_ref") == event.media_ref
    )


def _merge_transcript_events(
    history: list[dict[str, Any]],
    events: list[MentraTranscriptEvent],
    *,
    sitting_id: str,
) -> tuple[list[dict[str, Any]], int, int]:
    rows_by_sequence = _transcript_rows_by_sequence(history)
    expected = max(rows_by_sequence, default=0) + 1
    accepted = 0
    duplicates = 0
    merged = list(history)
    for event in events:
        if event.event_id != f"{sitting_id}:{event.sequence}":
            raise _SequenceConflict(expected)
        if event.sequence < expected:
            existing = rows_by_sequence.get(event.sequence)
            if existing is None or not _same_event(existing, event):
                raise _SequenceConflict(expected)
            duplicates += 1
            continue
        if event.sequence != expected:
            raise _SequenceConflict(expected)
        merged.append(_stored_event(event, received_at=_rfc3339(datetime.now(UTC))))
        expected += 1
        accepted += 1
    return merged, accepted, duplicates


def _expire_leases(now: float) -> None:
    for key, lease in list(_leases.items()):
        if lease.expires_at <= now:
            _leases.pop(key, None)
            _transcript_conflicts.pop((lease.user_id, key, lease.sitting_id), None)
            _image_finalize_errors.pop((lease.user_id, key, lease.sitting_id), None)


async def begin_shutdown_drain(begin_drain: Callable[[], bool]) -> bool:
    async with _lease_lock:
        _expire_leases(time.monotonic())
        if _leases or _start_claims:
            raise HTTPException(status_code=409, detail={
                "code": "mentra_session_active",
                "message": "Stop the Iris conversation on the phone first",
            })
        return begin_drain()


async def _release_start_claim_if_owned(lease_key: str, sitting_id: str) -> None:
    async with _lease_lock:
        claim = _start_claims.get(lease_key)
        if claim and claim[0] == sitting_id:
            _start_claims.pop(lease_key, None)


async def _require_active_lease(
    *, soul_id: str, user_id: str, sitting_id: str, renew: bool = False
) -> _Lease:
    async with _lease_lock:
        _expire_leases(time.monotonic())
        active = _leases.get(soul_id)
        if not active:
            raise HTTPException(status_code=404, detail="Mentra session not found")
        if active.sitting_id != sitting_id or active.user_id != user_id:
            raise HTTPException(status_code=404, detail="Mentra session not found")
        if renew:
            active = active._replace(expires_at=time.monotonic() + _LEASE_SECONDS)
            _leases[soul_id] = active
        return active


async def _private_model(request: Request, model: type[BaseModel], detail: str) -> BaseModel:
    try:
        return model.model_validate(await request.json())
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail=detail) from None


def _media_directory(root: Path, *, user_id: str, soul_id: str) -> Path:
    scope_key = hashlib.sha256(
        f"{user_id}\0{soul_id}\0{conversation_sources.MENTRA_CONVERSATION_ID}".encode()
    ).hexdigest()[:24]
    return root / "mentra_media" / scope_key


def _image_files(directory: Path, image_id: str) -> list[Path]:
    return [path for suffix in ("jpg", "png") if (path := directory / f"{image_id}.{suffix}").is_file()]


def _read_photo_filing(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("status") not in {
        "queued", "running", "complete", "failed", "discarded",
    }:
        raise RuntimeError(f"Invalid photo filing: {path}")
    return record


def _write_photo_filing(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
            temp_name = temp.name
            json.dump(record, temp, ensure_ascii=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)


def _require_image_embedding_config(config: dict[str, Any]) -> None:
    embedding = (config.get("llm") or {}).get("embedding") or {}
    if not str(embedding.get("api_key") or "").strip():
        raise HTTPException(
            status_code=503,
            detail="Mentra image embedding is not configured",
        )


def _rfc3339(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


async def _mint_gemini_token(
    *, api_key: str, model: str, voice: str, system_instruction: str, mode: str
) -> str:
    now = datetime.now(UTC)
    setup = {
        "model": f"models/{model}",
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "recall_memory",
                        "description": _RECALL_TOOL_DESCRIPTION,
                        "behavior": "NON_BLOCKING",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"query": {"type": "STRING"}},
                            "required": ["query"],
                        },
                    },
                    {
                        "name": "read_working_state",
                        "description": "Read your current working thoughts and intentions, including their IDs.",
                        "behavior": "NON_BLOCKING",
                        "parameters": {"type": "OBJECT", "properties": {}},
                    },
                    {
                        "name": "save_working_thought",
                        "description": "Save a working thought for future you. The oldest thought makes room for it.",
                        "behavior": "NON_BLOCKING",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"thought": {"type": "STRING"}},
                            "required": ["thought"],
                        },
                    },
                    {
                        "name": "annul_intention",
                        "description": "Mark a current intention completed, or let it go. Use the ID returned by read_working_state; add a note if you want to remember why.",
                        "behavior": "NON_BLOCKING",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "intention_id": {"type": "STRING"},
                                "status": {"type": "STRING", "enum": ["completed", "deleted"]},
                                "note": {"type": "STRING"},
                            },
                            "required": ["intention_id", "status"],
                        },
                    },
                    {
                        "name": "save_photo_caption",
                        "description": (
                            "Save your perception of the photo with its exact image_id, so you will remember "
                            "what this moment was about later on. Do not speak the caption out loud."
                        ),
                        "behavior": "NON_BLOCKING",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "image_id": {"type": "STRING"},
                                "caption": {"type": "STRING"},
                            },
                            "required": ["image_id", "caption"],
                        },
                    },
                    {
                        "name": "nothing_to_add",
                        "description": "Choose not to speak when there is nothing worthwhile to add to the conversation.",
                        "behavior": "NON_BLOCKING",
                        "parameters": {"type": "OBJECT", "properties": {}},
                    }
                ]
            }
        ],
        "realtimeInputConfig": {
            "automaticActivityDetection": (
                {"disabled": True}
                if mode == "manual"
                else {
                    "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                    "silenceDurationMs": 1_500,
                }
            ),
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "proactivity": {"proactiveAudio": True},
        "contextWindowCompression": {"slidingWindow": {}},
        "historyConfig": {},
    }
    # Gemini 3.8 removed this setting; sending it closes on the first audio input.
    if model not in ("gemini-3.8-live", "gemini-3.8-live-extended-thinking"):
        setup["generationConfig"]["enableAffectiveDialog"] = True
    if model == "gemini-3.8-live-extended-thinking":
        setup["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "LOW"}
    body = json.dumps(
        {
            "uses": 8,
            "expireTime": _rfc3339(now + timedelta(minutes=30)),
            "newSessionExpireTime": _rfc3339(now + timedelta(minutes=30)),
            "fieldMask": _TOKEN_SETUP_FIELD_MASK,
            "bidiGenerateContentSetup": setup,
        }
    ).encode()
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1alpha/auth_tokens",
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )

    def send() -> str:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.load(response)
        name = str(result.get("name") or "").strip() if isinstance(result, dict) else ""
        if not name:
            raise RuntimeError("Gemini token response did not include a name")
        return name

    return await asyncio.to_thread(send)


def _build_bootstrap_instruction(
    *, identity: str, narrative: str, anchors: dict[str, Any], all_categories_summary: str, chats: str,
    vision: bool = False, thinking: bool = False,
) -> str:
    blocks = [f"# Soul Presence\n\n{identity}"]
    if narrative:
        blocks.append(f"## My Narrative Self\n{narrative}")
    anchor_context = turn_contract.render_anchor_context(anchors, markdown=True)
    if anchor_context:
        blocks.append(anchor_context)
    if all_categories_summary:
        blocks.append(f"## My Categories\n\n{all_categories_summary}")
    if chats:
        blocks.append(f"## Recent Conversations and Activities\n{chats}")
    recall_guidance = _RECALL_GUIDANCE
    if vision:
        recall_guidance = recall_guidance.replace(
            "\n\n", "\n\nAlso use recall_memory if you see something you want to talk about.\n\n", 1,
        )
    blocks.append(f"## Memory and Live Tools\n\n{recall_guidance}")
    if vision:
        blocks.append(_VISION_GUIDANCE)
    else:
        blocks.append(_PHOTO_CAPTION_GUIDANCE)
        blocks.append(_IRIS_INVITATION_GUIDANCE)
    if thinking:
        blocks.append(_THINKING_COMPLETION_GUIDANCE)
    blocks.append(
        "## Our Conversation\n\nSpeak naturally and concisely for a live voice conversation. Use the supplied context "
        "when relevant, without reciting it or mentioning these instructions."
    )
    return "\n\n".join(blocks)


def _load_installations(storage_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    path = storage_dir / _INSTALLATIONS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Cannot read Mentra installation registry: {path}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(value, dict) for value in data.values()
    ):
        raise HTTPException(status_code=503, detail=f"Mentra installation registry is invalid: {path}")
    return data


def _write_installations(
    storage_dir: Path, installations: dict[str, dict[str, dict[str, Any]]]
) -> None:
    storage_dir.mkdir(parents=True, exist_ok=True)
    path = storage_dir / _INSTALLATIONS_FILE
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=storage_dir,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_name = tmp.name
            json.dump(installations, tmp, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass


def _stock_name(records: dict[str, dict[str, Any]]) -> str:
    used = {record.get("display_name") for record in records.values() if record.get("package_name") or record.get("host")}
    for number in range(1, 100):
        name = f"stock_{number:02d}"
        if name not in used:
            return name
    raise HTTPException(status_code=409, detail="All stock_01 through stock_99 names are in use")


def _host_reporting(record: dict[str, Any]) -> bool:
    seen_at = (record.get("host") or {}).get("seen_at")
    return seen_at is not None and time.time() - seen_at < 15


def _installation_status(storage_dir: Path, device_session_id: str) -> dict[str, Any]:
    records = _load_installations(storage_dir).get(_IRIS_PACKAGE, {})
    record = records.get(device_session_id) if device_session_id else None
    return {
        "installed_package": record.get("package_name") if record else None,
        "installed_version": record.get("version") if record else None,
        "installed_seen_at": record.get("seen_at") if record else None,
        "installed_soul": record.get("soul_id") if record else None,
        "installed_user": record.get("user_id") if record else None,
        "installed_device": record.get("device_session_id") if record else None,
        "host": record.get("host") if record else None,
        "installations": [
            {"device_session_id": key, **value, "host_reporting": _host_reporting(value)}
            for key, value in records.items()
            if value.get("package_name") or value.get("host")
        ],
    }


def register_mentra_routes(
    app: FastAPI,
    *,
    get_config: Callable[[], dict[str, Any]],
    get_activity_pause: Callable[[str, str], str | None],
    read_config: Callable[[], dict[str, Any]],
    is_draining: Callable[[], bool] = lambda: False,
    update_config: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    get_service_from_scope: Callable[[dict[str, str]], Any] | None = None,
    load_turn_state_and_soul_card: Callable[..., tuple[dict[str, Any], str | None, Any]] | None = None,
    build_identity_context: Callable[[str], str] | None = None,
    load_cross_chat_context: Callable[..., str] | None = None,
    load_current_history: Callable[..., list[dict[str, Any]]] | None = None,
    conversation_retrieve: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    record_call: Callable[..., None] | None = None,
    log_prompt: Callable[[str, str], None] | None = None,
    get_storage_dir: Callable[[], Path] | None = None,
    get_soul_lock: Callable[[str, str], asyncio.Lock] | None = None,
    write_conversation_state: Callable[..., Any] | None = None,
    prepare_auto_memorize: Callable[..., tuple[int, dict[str, Any] | None]] | None = None,
    schedule_auto_memorize: Callable[..., str] | None = None,
    get_resource_storage_dir: Callable[[], Path] | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    memorize_lock_key: Callable[[str, str], str] | None = None,
    memorize_inflight: dict[str, bool | None] | None = None,
    consolidation_running: dict[tuple[str, str], bool] | None = None,
    finish_memorize_claim: Callable[[str, bool], Awaitable[None]] | None = None,
    set_background_error: Callable[..., None] | None = None,
    prepare_annulment_memories: Callable[..., Awaitable[list[dict[str, Any]]]] | None = None,
    save_actual_annulments: Callable[..., list[str]] | None = None,
) -> None:
    register_soul_routes(
        app,
        get_config=get_config,
        prefix="/integration/mentra",
    )
    @app.get("/integration/mentra/owner")
    def mentra_owner() -> dict[str, str | None]:
        return {"user_id": read_owner(get_config())}

    @app.post("/integration/mentra/model", tags=["integration"])
    async def set_mentra_model(request: Request) -> dict[str, Any]:
        body = await _private_model(request, MentraModelSetting, "Invalid model setting")
        assert isinstance(body, MentraModelSetting)
        require_owner(get_config(), body.user_id)
        if update_config is None:
            raise HTTPException(status_code=503, detail="Config update is not configured")
        config = update_config({"mentra": {"model": body.model}})
        return {"ok": True, "configured_model": config["mentra"]["model"]}

    @app.post("/mentra/installations", dependencies=[Depends(require_local_owner_access)])
    async def reserve_installation(body: MentraInstallationTarget | None = None) -> dict[str, Any]:
        if get_storage_dir is None:
            raise HTTPException(status_code=503, detail="Mentra installation storage is not configured")
        user_id = read_owner(get_config())
        if not user_id:
            raise HTTPException(status_code=409, detail="Establish the OpenAlma owner first")
        async with _installation_lock:
            storage_dir = get_storage_dir()
            installations = _load_installations(storage_dir)
            records = installations.setdefault(_IRIS_PACKAGE, {})
            target = body.device_session_id if body else ""
            selected = records.get(target) if target else None
            if target and (not selected or selected.get("user_id") != user_id
                           or selected.get("host") or not selected.get("package_name")):
                raise HTTPException(status_code=409, detail="Choose an installed stock app")
            key = f"ticket-{secrets.token_urlsafe(18)}"
            record = {"installation_ticket": key, "target_device_session_id": target,
                      "user_id": user_id,
                      "display_name": selected["display_name"] if selected else _stock_name(records)}
            records[key] = record
            _write_installations(storage_dir, installations)
            return {**record, "device_session_id": target}

    @app.patch("/mentra/installations/{device_session_id}", dependencies=[Depends(require_local_owner_access)])
    async def rename_installation(device_session_id: str, body: MentraInstallationName) -> dict[str, str]:
        if get_storage_dir is None:
            raise HTTPException(status_code=503, detail="Mentra installation storage is not configured")
        async with _installation_lock:
            storage_dir = get_storage_dir()
            installations = _load_installations(storage_dir)
            record = installations.get(_IRIS_PACKAGE, {}).get(device_session_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Installation not found")
            record["display_name"] = body.display_name
            _write_installations(storage_dir, installations)
            return {"device_session_id": device_session_id, "display_name": body.display_name}

    @app.delete("/mentra/installations/{device_session_id}", dependencies=[Depends(require_local_owner_access)])
    async def forget_installation(device_session_id: str) -> dict[str, bool]:
        if get_storage_dir is None:
            raise HTTPException(status_code=503, detail="Mentra installation storage is not configured")
        async with _lease_lock:
            if any(lease.device_session_id == device_session_id and lease.expires_at > time.monotonic()
                   for lease in _leases.values()) or any(
                       claim[1] == device_session_id for claim in _start_claims.values()
                   ):
                raise HTTPException(status_code=409, detail="Stop Iris first")
            async with _installation_lock:
                storage_dir = get_storage_dir()
                installations = _load_installations(storage_dir)
                record = installations.get(_IRIS_PACKAGE, {}).get(device_session_id)
                if record and _host_reporting(record):
                    raise HTTPException(status_code=409, detail="Close the app and wait 15 seconds before forgetting it")
                if installations.get(_IRIS_PACKAGE, {}).pop(device_session_id, None) is None:
                    raise HTTPException(status_code=404, detail="Installation not found")
                _write_installations(storage_dir, installations)
        return {"ok": True}

    @app.post(
        "/integration/mentra/installation/seen", tags=["integration"]
    )
    async def mentra_installation_seen(body: MentraInstallationSeen) -> dict[str, str]:
        if get_storage_dir is None:
            raise HTTPException(
                status_code=503, detail="Mentra installation storage is not configured"
            )
        require_owner(get_config(), body.user_id)
        async with _installation_lock:
            storage_dir = get_storage_dir()
            installations = _load_installations(storage_dir)
            records = installations.setdefault(_IRIS_PACKAGE, {})
            record = records.get(body.device_session_id, {})
            if "target_device_session_id" in record:
                raise HTTPException(status_code=409, detail="Setup ticket is not an app ID")
            if body.host_package and record.get("package_name") and not record.get("host"):
                raise HTTPException(status_code=409, detail="Installed stock app cannot become a fork host")
            if body.installation_ticket:
                if body.host_package or record.get("host") or (
                    record and record.get("user_id") != body.user_id
                ):
                    raise HTTPException(status_code=409, detail="Setup ticket requires the same stock app owner")
                pending = records.get(body.installation_ticket)
                if pending and "target_device_session_id" in pending:
                    target = pending["target_device_session_id"]
                    if pending.get("user_id") != body.user_id or (target and target != body.device_session_id):
                        raise HTTPException(status_code=409, detail="Setup ticket does not match this app")
                    records.pop(body.installation_ticket)
                    record["installation_ticket"] = body.installation_ticket
                elif record.get("installation_ticket") != body.installation_ticket:
                    raise HTTPException(status_code=409, detail="Setup ticket is unavailable or already used")
            records[body.device_session_id] = record
            if not body.host_package and not record.get("host") and not record.get("package_name"):
                record["display_name"] = _stock_name(records)
            record.update({
                **body.model_dump(exclude={"host_package", "host_version", "installation_ticket"}),
                "seen_at": time.time(),
            })
            if body.host_package:
                record["host"] = {**record.get("host", {}), "host_package": body.host_package,
                                  "host_version": body.host_version}
            _write_installations(storage_dir, installations)
        return {"package_name": body.package_name, "version": body.version}

    @app.post("/integration/mentra/host/seen", tags=["integration"])
    async def mentra_host_seen(body: MentraHostSeen) -> dict[str, Any]:
        if get_storage_dir is None:
            raise HTTPException(
                status_code=503, detail="Mentra installation storage is not configured"
            )
        require_owner(get_config(), body.user_id)
        host = {
            "host_package": body.host_package,
            "host_version": body.host_version,
            "seen_at": time.time(),
        }
        async with _installation_lock:
            storage_dir = get_storage_dir()
            installations = _load_installations(storage_dir)
            record = installations.setdefault(_IRIS_PACKAGE, {}).setdefault(
                body.device_session_id, {}
            )
            if "target_device_session_id" in record or (record.get("package_name") and not record.get("host")):
                raise HTTPException(status_code=409, detail="Choose a fork host, not a stock app or setup ticket")
            record["host"] = host
            record.setdefault("display_name", body.default_name)
            _write_installations(storage_dir, installations)
        return host

    @app.get("/integration/mentra/status", tags=["integration"])
    async def mentra_status(
        user_id: str = "", soul_id: str = "", device_session_id: str = ""
    ) -> dict[str, Any]:
        user_id, soul_id = user_id.strip(), soul_id.strip()
        if bool(user_id) != bool(soul_id):
            raise HTTPException(status_code=422, detail="Provide both user and soul, or neither")
        device_session_id = device_session_id.strip()
        if device_session_id and not _DEVICE_SESSION_RE.fullmatch(device_session_id):
            raise HTTPException(status_code=422, detail="Invalid Mentra device scope")
        installation = (
            _installation_status(get_storage_dir(), device_session_id)
            if get_storage_dir is not None
            else {
                "installed_package": None,
                "installed_version": None,
                "installed_seen_at": None,
                "installed_soul": None,
                "installed_user": None,
                "installed_device": None,
                "host": None,
                "installations": [],
            }
        )
        config = read_config().get("mentra") or {}
        unscoped = not user_id
        if unscoped:
            user_id = read_owner(get_config()) or ""

        missing = [
            field
            for field in ("gemini_api_key", "voice")
            if not str(config.get(field) or "").strip()
        ]
        now = time.monotonic()
        async with _lease_lock:
            _expire_leases(now)
            active_pairs = [
                (key, lease) for key, lease in _leases.items()
                if lease.user_id == user_id and (unscoped or key == soul_id)
                and (not device_session_id or lease.device_session_id == device_session_id)
            ]
            active_pair = active_pairs[0] if active_pairs else None
            sessions = [{"device_session_id": lease.device_session_id, "soul_id": key,
                         "expires_in": max(0, int(lease.expires_at - now)), "mode": lease.mode}
                        for key, lease in active_pairs]
            busy = bool(_leases or _start_claims)
            starting = any((not device_session_id or claim[1] == device_session_id)
                           and (unscoped or key == soul_id) for key, claim in _start_claims.items())

        active_soul, active = active_pair if active_pair else ("", None)
        transcript_gap = False
        status_error = ""
        if active is not None:
            conflict_key = (active.user_id, active_soul, active.sitting_id)
            transcript_gap = conflict_key in _transcript_conflicts
            if _image_finalize_errors.get(conflict_key):
                status_error = "Photo memory processing failed"
        history_soul = active_soul if active else soul_id
        failed_photos = await photo_filings(user_id, history_soul) if user_id and history_soul else []
        if failed_photos:
            status_error = "Photo memory processing failed"
        if get_storage_dir is not None and user_id and history_soul:
            try:
                history = await asyncio.to_thread(
                    conversation_sources.load_mentra_history_snapshot,
                    storage_dir=get_storage_dir(),
                    user_id=user_id,
                    soul_id=history_soul,
                    conversation_id=conversation_sources.MENTRA_CONVERSATION_ID,
                )
                sitting_id = active.sitting_id if active else (
                    str(history[-1].get("event_id") or "").rsplit(":", 1)[0] if history else ""
                )
                transcript_gap = transcript_gap or any(
                    row.get("event_kind") == "transcript_gap"
                    and str(row.get("event_id") or "").startswith(f"{sitting_id}:")
                    for row in history
                )
            except (OSError, RuntimeError, ValueError):
                status_error = "Transcript status unavailable"

        if transcript_gap:
            state, detail = "transcript_gap", "Transcript durability gap"
        elif missing or status_error:
            state, detail = "degraded", status_error or "Mentra configuration incomplete"
        elif active is not None:
            state, detail = "active", "mcp lease active"
        else:
            state, detail = "ready", "Ready for phone connection"
        return {
            "state": state,
            "detail": detail,
            "active": active is not None,
            "configured_model": str(config.get("model") or "").strip() or None,
            "starting": starting,
            "busy": busy,
            "sessions": sessions,
            "transcript_gap": transcript_gap,
            "failed_photos": failed_photos,
            **installation,
            **(
                {"mode": active.mode, "expires_in": max(0, int(active.expires_at - now))}
                if active
                else {}
            ),
        }

    @app.get("/integration/mentra/earcons/{name}.wav", tags=["integration"])
    async def mentra_earcon(
        name: Literal["listen-start", "listen-stop", "disconnected"],
    ) -> FileResponse:
        return FileResponse(_EARCON_DIR / f"{name}.wav", media_type="audio/wav")

    @app.get("/integration/mentra/health", tags=["integration"])
    async def mentra_health() -> dict[str, bool]:
        return {"ok": True}

    def _publish_transcript_events(
        *, user_id: str, soul_id: str, sitting_id: str,
        events: list[MentraTranscriptEvent], recovery: bool = False,
    ) -> dict[str, Any]:
        # Both callers hold the existing Soul lock through publication and state repair.
        conversation_id = conversation_sources.MENTRA_CONVERSATION_ID
        memorize_check_queued = False
        storage_dir = get_storage_dir()
        history = conversation_sources.load_mentra_history_snapshot(
            storage_dir=storage_dir,
            user_id=user_id,
            soul_id=soul_id,
            conversation_id=conversation_id,
        )
        try:
            merged, accepted, duplicates = _merge_transcript_events(
                history,
                events,
                sitting_id=sitting_id,
            )
        except _SequenceConflict as exc:
            detail: dict[str, Any] = {"expected_sequence": exc.expected_sequence}
            if recovery:
                detail["code"] = "mentra_recovery_conflict"
            else:
                conflict_key = (user_id, soul_id, sitting_id)
                _transcript_conflicts[conflict_key] = max(
                    _transcript_conflicts.get(conflict_key, 0),
                    max(event.sequence for event in events),
                )
            raise HTTPException(status_code=409, detail=detail) from None
        conversation_sources.persist_mentra_history_snapshot(
            storage_dir=storage_dir,
            user_id=user_id,
            soul_id=soul_id,
            conversation_id=conversation_id,
            history=merged,
        )
        conflict_key = (user_id, soul_id, sitting_id)
        if _next_transcript_sequence(merged) - 1 >= _transcript_conflicts.get(conflict_key, 0):
            _transcript_conflicts.pop(conflict_key, None)
        write_conversation_state(
            conversation_id,
            soul_id=soul_id,
            user_id=user_id,
            updates={"memorize_chat": True},
        )
        if any(event.event_kind != "transcript_gap" for event in events):
            projected_history = conversation_sources.load_mentra_tail(
                storage_dir=storage_dir,
                user_id=user_id,
                soul_id=soul_id,
                conversation_id=conversation_id,
                since_cursor=-1,
                recent_fallback_messages=0,
            )
            conversation_state, _soul_card, _db_path = load_turn_state_and_soul_card(
                conversation_id,
                user_id=user_id,
                soul_id=soul_id,
            )
            safe = {"memorize_chat": True}
            _tokens, payload = prepare_auto_memorize(
                conversation_id,
                user_id,
                soul_id,
                safe,
                conversation_state,
                projected_history,
                dry_run=False,
            )
            if payload is not None:
                schedule_auto_memorize(
                    payload,
                    conversation_id,
                    user_id,
                    soul_id,
                    safe,
                    projected_history,
                )
                memorize_check_queued = True

        return {
            "ok": True,
            "conversation_id": conversation_id,
            "ack_sequence": _next_transcript_sequence(merged) - 1,
            "accepted": accepted,
            "duplicates": duplicates,
            "memorize_check_queued": memorize_check_queued,
        }

    @app.post("/integration/mentra/session/start", tags=["integration"])
    async def mentra_session_start(request: Request) -> dict[str, Any]:
        body = await _private_model(request, MentraSessionStart, "Invalid session start")
        assert isinstance(body, MentraSessionStart)
        started_at = time.monotonic()
        phase_started = started_at
        timings: dict[str, int] = {}
        scope = {"user_id": body.user_id, "soul_id": body.soul_id}

        def require_unpaused() -> None:
            reason = get_activity_pause(body.user_id, body.soul_id)
            if reason:
                raise HTTPException(status_code=409, detail={
                    "code": "soul_paused", "soul_id": body.soul_id,
                    "message": f"{body.soul_id} is paused. Retry in OpenAlma launcher.", "reason": reason,
                })

        await photo_filings(body.user_id, body.soul_id, recover=True)
        require_unpaused()

        def record_failure(exc: Exception) -> None:
            if record_call is not None:
                record_call(
                    "mentra.start",
                    {"user": scope},
                    ok=False,
                    info={**timings, "totalMs": int((time.monotonic() - started_at) * 1000)},
                    error=f"{type(exc).__name__}: {exc}",
                )

        def reject_start(status_code: int, detail: str) -> None:
            exc = HTTPException(status_code=status_code, detail=detail)
            record_failure(exc)
            raise exc

        if (
            get_service_from_scope is None
            or load_turn_state_and_soul_card is None
            or build_identity_context is None
            or load_cross_chat_context is None
            or get_storage_dir is None
            or get_soul_lock is None
        ):
            reject_start(503, "Mentra session bootstrap is not configured")
        if body.recovery is not None and (
            write_conversation_state is None
            or prepare_auto_memorize is None
            or schedule_auto_memorize is None
        ):
            reject_start(503, "Mentra transcript persistence is not configured")

        config = read_config().get("mentra") or {}
        api_key = str(config.get("gemini_api_key") or "").strip()
        if not api_key:
            reject_start(503, "Mentra Gemini credential is not configured")
        model = body.model or str(config.get("model") or "").strip()
        voice = str(config.get("voice") or "").strip()
        warning_seconds = config.get("session_warning_seconds", 0)
        if not model:
            reject_start(503, "Mentra Gemini model is not configured")
        if not voice:
            reject_start(503, "Mentra Gemini voice is not configured")
        if isinstance(warning_seconds, bool) or not isinstance(warning_seconds, int) or warning_seconds < 0:
            reject_start(503, "Mentra session warning must be a non-negative integer")
        lease_key = body.soul_id
        conversation_id = conversation_sources.MENTRA_CONVERSATION_ID
        sitting_id = secrets.token_urlsafe(18)
        storage_dir = get_storage_dir()

        async with _lease_lock:
            if is_draining():
                reject_start(503, "memU Server is stopping; start Iris after restarting it")
            _expire_leases(time.monotonic())
            active = _leases.get(lease_key)
            if active and (
                active.device_session_id != body.device_session_id
                or active.user_id != body.user_id
            ):
                reject_start(409, "Another Mentra session is active")
            if lease_key in _start_claims:
                reject_start(409, "Mentra session start is already in progress")
            _start_claims[lease_key] = (sitting_id, body.device_session_id)
        timings["setupMs"] = int((time.monotonic() - phase_started) * 1000)
        recovery_ack = None

        try:
            phase_started = time.monotonic()
            try:
                service = get_service_from_scope(scope)
                anchors = await service.ensure_dossier_anchors(scope)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            finally:
                timings["anchorsMs"] = int((time.monotonic() - phase_started) * 1000)

            async with (get_soul_lock(body.user_id, body.soul_id) if body.recovery is not None else nullcontext()):
                if body.recovery is not None:
                    _publish_transcript_events(
                        user_id=body.user_id, soul_id=body.soul_id,
                        sitting_id=body.recovery.sitting_id, events=body.recovery.events, recovery=True,
                    )
                    recovery_ack = {
                        "sitting_id": body.recovery.sitting_id,
                        "ack_sequence": body.recovery.events[-1].sequence,
                    }
                    require_unpaused()

                phase_started = time.monotonic()
                try:
                    _, narrative, _ = load_turn_state_and_soul_card(
                        conversation_id, user_id=body.user_id, soul_id=body.soul_id
                    )
                finally:
                    timings["stateMs"] = int((time.monotonic() - phase_started) * 1000)

                phase_started = time.monotonic()
                try:
                    history_before_context = conversation_sources.load_mentra_history_snapshot(
                        storage_dir=storage_dir,
                        user_id=body.user_id,
                        soul_id=body.soul_id,
                        conversation_id=conversation_id,
                    )
                    context_next_sequence = _next_transcript_sequence(history_before_context)
                    chats = load_cross_chat_context(
                        user_id=body.user_id,
                        soul_id=body.soul_id,
                        conversation_id=conversation_id,
                    )
                    instruction = _build_bootstrap_instruction(
                        identity=build_identity_context(body.soul_id),
                        narrative=str(narrative or "").strip(),
                        anchors=anchors,
                        all_categories_summary=service.build_dossier_index(scope),
                        chats=str(chats or "").strip(),
                        vision=body.vision,
                        thinking=model == "gemini-3.8-live-extended-thinking",
                    )
                    if log_prompt is not None:
                        log_prompt(instruction, model)
                finally:
                    timings["contextMs"] = int((time.monotonic() - phase_started) * 1000)

            phase_started = time.monotonic()
            try:
                token = await _mint_gemini_token(
                    api_key=api_key,
                    model=model,
                    voice=voice,
                    system_instruction=instruction,
                    mode=body.mode,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=502, detail="Gemini session token request failed"
                ) from exc
            finally:
                timings["tokenMs"] = int((time.monotonic() - phase_started) * 1000)
            async with get_soul_lock(body.user_id, body.soul_id):
                history = conversation_sources.load_mentra_history_snapshot(
                    storage_dir=storage_dir,
                    user_id=body.user_id,
                    soul_id=body.soul_id,
                    conversation_id=conversation_id,
                )
                next_sequence = _next_transcript_sequence(history)
                if next_sequence != context_next_sequence:
                    raise HTTPException(status_code=409, detail={"code": _HISTORY_CHANGED_CODE})
                async with _lease_lock:
                    _expire_leases(time.monotonic())
                    active = _leases.get(lease_key)
                    if active and (
                        active.device_session_id != body.device_session_id
                        or active.user_id != body.user_id
                    ):
                        raise HTTPException(
                            status_code=409, detail="Another Mentra session is active"
                        )
                    require_unpaused()
                    if active:
                        _transcript_conflicts.pop((active.user_id, lease_key, active.sitting_id), None)
                        _image_finalize_errors.pop((active.user_id, lease_key, active.sitting_id), None)
                    _leases[lease_key] = _Lease(
                        sitting_id,
                        body.user_id,
                        body.device_session_id,
                        time.monotonic() + _LEASE_SECONDS,
                        model,
                        voice,
                        instruction,
                        body.mode,
                    )
                    _start_claims.pop(lease_key, None)
        except Exception as exc:
            record_failure(exc)
            raise
        finally:
            await _release_start_claim_if_owned(lease_key, sitting_id)

        if record_call is not None:
            record_call(
                "mentra.start",
                {"user": scope},
                ok=True,
                info={**timings, "totalMs": int((time.monotonic() - started_at) * 1000)},
            )

        return {
            "ok": True,
            "session_id": sitting_id,
            "conversation_id": conversation_id,
            "next_transcript_sequence": next_sequence,
            "recovery": recovery_ack,
            "photo_work_protocol": body.photo_work_protocol,
            "model": model,
            "voice": voice,
            "ephemeral_token": token,
            "websocket": {
                "api_version": "v1beta",
                "method": "BidiGenerateContentConstrained",
                "input_audio_rate_hz": 16000,
                "output_audio_rate_hz": 24000,
            },
            "lease_seconds": _LEASE_SECONDS,
            "session_warning_seconds": warning_seconds,
        }

    @app.post(
        "/integration/mentra/session/{session_id}/token",
        tags=["integration"],
    )
    async def mentra_session_token(
        session_id: str, body: MentraSessionScope
    ) -> dict[str, str]:
        started_at = time.monotonic()
        scope = {"user_id": body.user_id, "soul_id": body.soul_id}

        def record_token(*, ok: bool, error: str | None = None) -> None:
            if record_call is not None:
                record_call(
                    "mentra.token",
                    {"user": scope},
                    ok=ok,
                    info={"wallMs": int((time.monotonic() - started_at) * 1000)},
                    **({"error": error} if error else {}),
                )

        config = get_config().get("mentra") or {}
        api_key = str(config.get("gemini_api_key") or "").strip()
        if not api_key:
            record_token(ok=False, error="credential_not_configured")
            raise HTTPException(
                status_code=503,
                detail="Mentra Gemini credential is not configured",
            )

        try:
            active = await _require_active_lease(
                soul_id=body.soul_id, user_id=body.user_id, sitting_id=session_id
            )
        except HTTPException:
            record_token(ok=False, error="session_not_found")
            raise
        try:
            token = await _mint_gemini_token(
                api_key=api_key,
                model=active.model,
                voice=active.voice,
                system_instruction=active.system_instruction,
                mode=active.mode,
            )
        except Exception as exc:
            record_token(ok=False, error="provider_mint_failed")
            raise HTTPException(
                status_code=502, detail="Gemini session token request failed"
            ) from exc

        async with _lease_lock:
            _expire_leases(time.monotonic())
            current = _leases.get(body.soul_id)
            if (
                not current
                or current.sitting_id != session_id
                or current.user_id != body.user_id
            ):
                record_token(ok=False, error="session_not_found_after_mint")
                raise HTTPException(status_code=404, detail="Mentra session not found")
        record_token(ok=True)
        return {"ephemeral_token": token}

    @app.post(
        "/integration/mentra/session/{session_id}/heartbeat",
        tags=["integration"],
    )
    async def mentra_session_heartbeat(session_id: str, body: MentraSessionScope) -> dict[str, Any]:
        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=session_id, renew=True
        )
        errors = _image_finalize_errors.get((body.user_id, body.soul_id, session_id))
        return {
            "ok": True,
            "pause_reason": get_activity_pause(body.user_id, body.soul_id),
            **(
                {"background_error": "Photo memory processing failed; the original remains saved."}
                if errors
                else {}
            ),
        }

    async def require_working_access(sitting_id: str, body: MentraSessionScope) -> None:
        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
        )
        require_owner(get_config(), body.user_id)
        reason = get_activity_pause(body.user_id, body.soul_id)
        if reason:
            raise HTTPException(status_code=409, detail={
                "code": "soul_paused", "soul_id": body.soul_id,
                "message": f"{body.soul_id} is paused. Retry in OpenAlma launcher.", "reason": reason,
            })
        if load_turn_state_and_soul_card is None:
            raise HTTPException(status_code=503, detail="Mentra working state is not configured")

    def working_state(body: MentraSessionScope) -> dict[str, Any]:
        state, _, _ = load_turn_state_and_soul_card(
            conversation_sources.MENTRA_CONVERSATION_ID,
            user_id=body.user_id, soul_id=body.soul_id,
        )
        return state

    @asynccontextmanager
    async def admit_working_write(sitting_id: str, body: MentraSessionScope):
        if get_soul_lock is None:
            raise HTTPException(status_code=503, detail="Mentra working state writes are not configured")
        lock = get_soul_lock(body.user_id, body.soul_id)
        if lock.locked():
            yield False
            return
        try:
            await asyncio.wait_for(lock.acquire(), timeout=_RECALL_TIMEOUT_SECONDS)
        except TimeoutError:
            yield False
            return
        try:
            await require_working_access(sitting_id, body)
            yield True
        finally:
            lock.release()

    busy = {"ok": False, "status": "busy", "message": "busy, not saved"}

    @app.post(
        "/integration/mentra/session/{sitting_id}/working-state",
        tags=["integration"],
    )
    async def mentra_working_state(
        sitting_id: str, body: MentraWorkingStateRequest
    ) -> dict[str, Any]:
        await require_working_access(sitting_id, body)
        state = working_state(body)
        return {
            "ok": True,
            "working_thoughts": normalize_memory_cache(state.get("memory_cache")),
            "intentions": validate_intentions(state.get("intentions_active", [])),
        }

    @app.post(
        "/integration/mentra/session/{sitting_id}/working-thought",
        tags=["integration"],
    )
    async def mentra_working_thought(
        sitting_id: str, body: MentraWorkingThoughtRequest
    ) -> dict[str, Any]:
        await require_working_access(sitting_id, body)
        if write_conversation_state is None:
            raise HTTPException(status_code=503, detail="Mentra working state writes are not configured")
        async with admit_working_write(sitting_id, body) as admitted:
            if not admitted:
                return busy
            state = working_state(body)
            write_conversation_state(
                conversation_sources.MENTRA_CONVERSATION_ID,
                user_id=body.user_id, soul_id=body.soul_id,
                updates={"memory_cache": append_memory_cache_entry(state.get("memory_cache"), body.thought)},
            )
        return {"ok": True, "status": "saved", **(
            {"truncated": True} if len(body.thought) > MAX_MEMORY_CACHE_ENTRY_CHARS else {}
        )}

    @app.post(
        "/integration/mentra/session/{sitting_id}/annul-intention",
        tags=["integration"],
    )
    async def mentra_annul_intention(
        sitting_id: str, body: MentraAnnulIntentionRequest
    ) -> dict[str, Any]:
        await require_working_access(sitting_id, body)
        if (
            get_soul_lock is None or get_service_from_scope is None
            or prepare_annulment_memories is None or save_actual_annulments is None
        ):
            raise HTTPException(status_code=503, detail="Mentra intention writes are not configured")
        if get_soul_lock(body.user_id, body.soul_id).locked():
            return busy
        service = get_service_from_scope({"user_id": body.user_id, "soul_id": body.soul_id})
        try:
            async with asyncio.timeout(_RECALL_TIMEOUT_SECONDS) as deadline:
                try:
                    prepared = await prepare_annulment_memories(
                        svc=service,
                        intentions_before=working_state(body).get("intentions_active", []),
                        annulments=[{
                            "intention_id": body.intention_id, "status": body.status, "note": body.note,
                        }],
                    )
                except TimeoutError:
                    return busy
                async with admit_working_write(sitting_id, body) as admitted:
                    if not admitted:
                        return busy
                    current = validate_intentions(working_state(body).get("intentions_active", []))
                    if not any(item["id"] == body.intention_id for item in current):
                        return {"ok": False, "status": "not_found", "message": "intention not found"}
                    memory_ids = save_actual_annulments(
                        service=service, user_id=body.user_id, soul_id=body.soul_id,
                        conversation_id=conversation_sources.MENTRA_CONVERSATION_ID,
                        current_intentions=current, annulment_ids=[body.intention_id], prepared=prepared,
                    )
        except TimeoutError:
            if not deadline.expired():
                raise
            return busy
        return {"ok": True, "status": "removed", "memory_ids": memory_ids}

    @app.post(
        "/integration/mentra/session/{sitting_id}/recall",
        tags=["integration"],
    )
    async def mentra_recall(
        sitting_id: str, body: MentraRecallRequest
    ) -> dict[str, Any]:
        if load_current_history is None or conversation_retrieve is None:
            raise HTTPException(status_code=503, detail="Mentra recall is not configured")

        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
        )
        conversation_id = conversation_sources.MENTRA_CONVERSATION_ID

        scope = {
            "user_id": body.user_id,
            "soul_id": body.soul_id,
            "conversation_id": conversation_id,
        }
        started_at = time.monotonic()
        try:
            history = load_current_history(
                user_id=body.user_id,
                soul_id=body.soul_id,
                conversation_id=conversation_id,
            )
            payload = {
                "user": scope,
                "message": body.query,
                "query": body.query,
                "history": history,
                "force_retrieve": True,
                "_read_only_retrieve": True,
                "mental_health_addon": False,
            }
            async with asyncio.timeout(_RECALL_TIMEOUT_SECONDS):
                retrieve_out = await conversation_retrieve(conversation_id, payload)
        except TimeoutError as exc:
            if record_call is not None:
                record_call(
                    "mentra.recall",
                    {"user": scope},
                    ok=False,
                    error="TimeoutError",
                )
            raise HTTPException(
                status_code=502, detail="Mentra memory recall failed"
            ) from exc
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get("code") == "soul_paused":
                raise
            status = 502 if exc.status_code == 504 else exc.status_code
            if record_call is not None:
                record_call(
                    "mentra.recall",
                    {"user": scope},
                    ok=False,
                    error=f"HTTP {status}: {exc.detail}",
                )
            raise HTTPException(status_code=status, detail="Mentra memory recall failed") from exc
        except Exception as exc:
            if record_call is not None:
                record_call(
                    "mentra.recall",
                    {"user": scope},
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise HTTPException(status_code=500, detail="Mentra memory recall failed") from exc
        result = retrieve_out.get("result")
        context = turn_contract.render_retrieve_context(result)
        categories = result.get("categories") if isinstance(result, dict) else None
        items = result.get("items") if isinstance(result, dict) else None
        retrieve_ms = retrieve_out.get("retrieve_ms")
        if record_call is not None:
            record_call(
                "mentra.recall",
                {"user": scope},
                ok=True,
                info={
                    "wallMs": int((time.monotonic() - started_at) * 1000),
                    "retrieveMs": retrieve_ms,
                    "resultCounts": {
                        "categories": len(categories) if isinstance(categories, list) else 0,
                        "items": len(items) if isinstance(items, list) else 0,
                    },
                },
            )
        return {
            "ok": True,
            "context": context or "No relevant memory found.",
            "retrieve_ms": retrieve_ms,
        }

    @app.post(
        "/integration/mentra/session/{sitting_id}/snapshot",
        tags=["integration"],
    )
    async def mentra_snapshot(sitting_id: str, request: Request) -> dict[str, Any]:
        if get_resource_storage_dir is None:
            raise HTTPException(status_code=503, detail="Mentra snapshot storage is not configured")
        body = await _private_model(request, MentraSnapshotRequest, "Invalid snapshot")
        assert isinstance(body, MentraSnapshotRequest)
        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
        )
        try:
            image_bytes = base64.b64decode(body.data, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=422, detail="Invalid snapshot data") from None
        if not image_bytes:
            raise HTTPException(status_code=422, detail="Snapshot is empty")

        extension = "jpg" if body.mime_type == "image/jpeg" else "png"
        root = get_resource_storage_dir()
        target = _media_directory(
            root, user_id=body.user_id, soul_id=body.soul_id
        ) / f"{body.image_id}.{extension}"
        media_ref = str(target.relative_to(root))
        target.parent.mkdir(parents=True, exist_ok=True)
        existing_files = _image_files(target.parent, body.image_id)
        if existing_files:
            if len(existing_files) != 1 or existing_files[0].read_bytes() != image_bytes:
                raise HTTPException(status_code=409, detail="Snapshot image id conflicts")
            existing_ref = str(existing_files[0].relative_to(root))
            return {"ok": True, "media_ref": existing_ref, "duplicate": True}

        temp_name = ""
        duplicate = False
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                temp.write(image_bytes)
                temp.flush()
                os.fsync(temp.fileno())
                temp_name = temp.name
            try:
                os.link(temp_name, target)
            except FileExistsError:
                if target.read_bytes() != image_bytes:
                    raise HTTPException(status_code=409, detail="Snapshot image id conflicts") from None
                duplicate = True
        except OSError:
            if temp_name:
                Path(temp_name).unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail="Mentra snapshot write failed") from None
        finally:
            if temp_name:
                Path(temp_name).unlink(missing_ok=True)
        return {"ok": True, "media_ref": media_ref, "duplicate": duplicate}

    @app.post(
        "/integration/mentra/session/{sitting_id}/snapshot/replay",
        tags=["integration"],
    )
    async def mentra_snapshot_replay(sitting_id: str, request: Request) -> dict[str, Any]:
        if get_resource_storage_dir is None:
            raise HTTPException(status_code=503, detail="Mentra snapshot storage is not configured")
        body = await _private_model(request, MentraImageRequest, "Invalid snapshot replay")
        assert isinstance(body, MentraImageRequest)
        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
        )
        directory = _media_directory(
            get_resource_storage_dir(), user_id=body.user_id, soul_id=body.soul_id
        )
        matches = _image_files(directory, body.image_id)
        if len(matches) != 1:
            raise HTTPException(status_code=404, detail="Mentra snapshot not found")
        path = matches[0]
        result: dict[str, Any] = {
            "media_ref": str(path.relative_to(get_resource_storage_dir())),
            "mime_type": "image/jpeg" if path.suffix == ".jpg" else "image/png",
            "data": base64.b64encode(path.read_bytes()).decode(),
        }
        filing_path = directory / f"{body.image_id}.filing.json"
        if filing_path.exists():
            record = _read_photo_filing(filing_path)
            if (any(record[key] != getattr(body, key) for key in ("user_id", "soul_id", "image_id"))
                    or record["media_ref"] != result["media_ref"]):
                raise HTTPException(status_code=409, detail="Snapshot filing identity conflicts")
            result["filing"] = {key: record[key] for key in ("caption", "caption_event_id", "status")}
        return result

    @app.post(
        "/integration/mentra/session/{sitting_id}/snapshot/finalize",
        tags=["integration"],
    )
    async def mentra_snapshot_finalize(sitting_id: str, request: Request) -> dict[str, Any]:
        if (
            get_service_from_scope is None
            or get_resource_storage_dir is None
            or background_tasks is None
            or memorize_lock_key is None
            or memorize_inflight is None
            or consolidation_running is None
            or finish_memorize_claim is None
        ):
            raise HTTPException(status_code=503, detail="Mentra snapshot finalization is not configured")
        body = await _private_model(
            request, MentraSnapshotFinalizeRequest, "Invalid snapshot finalization"
        )
        assert isinstance(body, MentraSnapshotFinalizeRequest)
        await _require_active_lease(
            soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
        )
        root = get_resource_storage_dir()
        media_dir = _media_directory(root, user_id=body.user_id, soul_id=body.soul_id)
        filing_path = media_dir / f"{body.image_id}.filing.json"
        # Accepted ownership survives history replacement and a lost acknowledgment.
        if filing_path.exists():
            record = _read_photo_filing(filing_path)
            if any(record[key] != getattr(body, key) for key in ("user_id", "soul_id", "image_id", "caption")):
                raise HTTPException(status_code=409, detail="Snapshot caption conflicts")
            if body.time and record.get("time") != body.time.model_dump(by_alias=True, exclude_none=True):
                raise HTTPException(status_code=409, detail="Snapshot photo time conflicts")
            return await queue_photo_filing(filing_path, record, sitting_id)
        matches = _image_files(media_dir, body.image_id)
        if len(matches) != 1:
            raise HTTPException(status_code=404, detail="Mentra snapshot not found")
        media_ref = str(matches[0].relative_to(root))
        _require_image_embedding_config(get_config())
        record = {
            "user_id": body.user_id, "soul_id": body.soul_id, "image_id": body.image_id,
            "media_ref": media_ref, "caption": body.caption,
            "caption_event_id": body.caption_event_id,
            "source_timestamp": body.time.source_timestamp() if body.time else _rfc3339(datetime.now(UTC)),
            **({"time": body.time.model_dump(by_alias=True, exclude_none=True)} if body.time else {}),
            "status": "queued",
        }
        return await queue_photo_filing(filing_path, record, sitting_id)

    async def queue_photo_filing(
        path: Path, record: dict[str, Any], sitting_id: str = "", *, retry: bool = False,
    ) -> dict[str, Any]:
        if any(value is None for value in (get_service_from_scope, background_tasks, memorize_lock_key,
                                          memorize_inflight, consolidation_running, finish_memorize_claim)):
            raise HTTPException(status_code=503, detail="Mentra snapshot finalization is not configured")
        if path.exists():
            saved = _read_photo_filing(path)
            if any(saved[key] != record[key] for key in ("user_id", "soul_id", "image_id", "media_ref", "caption")):
                raise HTTPException(status_code=409, detail="Snapshot caption conflicts")
            if "time" in record and saved.get("time") != record["time"]:
                raise HTTPException(status_code=409, detail="Snapshot photo time conflicts")
            record = saved
            if record["status"] in {"complete", "discarded"}:
                return {"ok": True, "durable": True, "queued": False, "duplicate": True}
            if record["status"] == "failed" and not retry:
                return {"ok": True, "durable": True, "queued": False, "failed": True}
        body = MentraSnapshotFinalizeRequest(**{key: record[key] for key in (
            "user_id", "soul_id", "image_id", "caption", "caption_event_id",
        )})
        media_ref = record["media_ref"]
        scope = {
            "user_id": body.user_id,
            "soul_id": body.soul_id,
            "conversation_id": conversation_sources.MENTRA_CONVERSATION_ID,
        }
        service = get_service_from_scope(scope)
        resource_root = get_resource_storage_dir().resolve()
        resource_scope = {"user_id": body.user_id, "soul_id": body.soul_id}
        task_key = (body.user_id, body.soul_id, media_ref)
        pending = _image_finalize_tasks.get(task_key)
        if pending is not None:
            if pending[0] != body.caption:
                raise HTTPException(status_code=409, detail="Snapshot caption conflicts")
            # Only an explicit check transfers the worker's outcome to a replacement sitting.
            if sitting_id:
                _image_finalize_tasks[task_key] = (pending[0], pending[1], sitting_id)
            if not path.exists():
                _write_photo_filing(path, record)
            return {"ok": True, "durable": True, "queued": True, "duplicate": True}

        existing = next(
            (
                resource
                for resource in service.database.resource_repo.list_resources(resource_scope).values()
                if resource.url == media_ref and resource.modality == "image"
            ),
            None,
        )
        if existing is not None:
            if str(existing.caption or "").strip() != body.caption:
                raise HTTPException(status_code=409, detail="Snapshot caption conflicts")
            linked = service.database.memory_item_repo.list_items(
                {**resource_scope, "resource_id": existing.id},
                include_embeddings=False, include_merged=True, include_superseded=True,
            )
            if linked:
                if not path.exists():
                    record["status"] = "complete"
                    _write_photo_filing(path, record)
                    return {"ok": True, "durable": True, "queued": False, "duplicate": True}

        record["status"] = "queued"
        _write_photo_filing(path, record)
        # Capture all predecessors so a cancelled middle photo cannot release later work early.
        predecessors = [entry[1] for key, entry in _image_finalize_tasks.items() if key[:2] == task_key[:2]]

        async def memorize_image() -> Any:
            if predecessors:
                await asyncio.shield(asyncio.gather(*predecessors, return_exceptions=True))
            marker = memorize_lock_key(body.user_id, body.soul_id)
            while True:
                if is_draining():
                    return  # Leave the queued receipt for recovery; no paid call has started.
                if marker in memorize_inflight or (body.user_id, body.soul_id) in consolidation_running:
                    await asyncio.sleep(0.05)
                elif get_activity_pause(body.user_id, body.soul_id):
                    # Check durable pause only after claims clear, and avoid tight DB polling.
                    await asyncio.sleep(1)
                else:
                    break
            # Check and reserve without yielding; never hold the reply lock over providers.
            memorize_inflight[marker] = None
            try:
                current_service = get_service_from_scope(scope)
                if (current_service._storage_fingerprint != service._storage_fingerprint
                        or get_resource_storage_dir().resolve() != resource_root):
                    raise RuntimeError("Photo filing storage changed while waiting; original receipt retained")
                record["status"] = "running"
                _write_photo_filing(path, record)
                result = await current_service.memorize(
                    resource_url=media_ref,
                    modality="image",
                    user=scope,
                    caption=body.caption,
                    source_timestamp=record["source_timestamp"],
                    resume_image_filing=True,
                )
                record["status"] = "complete"
                _write_photo_filing(path, record)
                return result
            except Exception:
                record["status"] = "failed"
                _write_photo_filing(path, record)
                raise
            finally:
                # Photo failure does not pause Memorize or discard its waiting capture.
                await finish_memorize_claim(marker, True)

        task = asyncio.create_task(memorize_image())
        _image_finalize_tasks[task_key] = (body.caption, task, sitting_id)
        background_tasks.add(task)

        def finish(done: asyncio.Task[Any]) -> None:
            _, _, observer = _image_finalize_tasks.pop(task_key)
            background_tasks.discard(done)
            error_key = (body.user_id, body.soul_id, observer)
            try:
                done.result()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logging.getLogger(__name__).exception("Photo filing failed: %s", body.image_id)
                active = _leases.get(body.soul_id)
                if (
                    active
                    and active.sitting_id == observer
                    and active.user_id == body.user_id
                    and active.expires_at > time.monotonic()
                ):
                    _image_finalize_errors.setdefault(error_key, set()).add(media_ref)
                if set_background_error is not None:
                    set_background_error(
                        scope["conversation_id"],
                        soul_id=body.soul_id,
                        user_id=body.user_id,
                        code="mentra_image_finalize_failed",
                        detail=type(exc).__name__,
                    )
            else:
                if record["status"] == "complete":
                    _clear_image_finalize_errors(body.user_id, body.soul_id, media_ref)

        task.add_done_callback(finish)
        return {"ok": True, "durable": True, "queued": True, "duplicate": False}

    async def photo_filings(user_id: str, soul_id: str, *, recover: bool = False) -> list[str]:
        if get_resource_storage_dir is None:
            return []
        directory = _media_directory(get_resource_storage_dir(), user_id=user_id, soul_id=soul_id)
        failures = []
        for path in sorted(directory.glob("*.filing.json")):
            require_owner(get_config(), user_id)
            record = _read_photo_filing(path)
            if (record["user_id"], record["soul_id"]) != (user_id, soul_id):
                raise RuntimeError("Photo filing scope mismatch")
            if recover and record["status"] in {"queued", "running"}:
                await queue_photo_filing(path, record)
            elif record["status"] == "failed":
                failures.append(record["image_id"])
        return failures

    def scoped_photo_filing(image_id: str, body: MentraSessionScope) -> tuple[Path, dict[str, Any]]:
        require_owner(get_config(), body.user_id)
        if get_resource_storage_dir is None or not _IMAGE_ID_RE.fullmatch(image_id):
            raise HTTPException(status_code=404, detail="Photo filing not found")
        path = _media_directory(get_resource_storage_dir(), user_id=body.user_id,
                                soul_id=body.soul_id) / f"{image_id}.filing.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Photo filing not found")
        record = _read_photo_filing(path)
        if (record["user_id"], record["soul_id"], record["image_id"]) != (body.user_id, body.soul_id, image_id):
            raise HTTPException(status_code=409, detail="Photo filing scope mismatch")
        return path, record

    @app.post("/integration/mentra/photos/{image_id}/retry", tags=["integration"])
    async def retry_photo(image_id: str, body: MentraSessionScope) -> dict[str, Any]:
        path, record = scoped_photo_filing(image_id, body)
        return await queue_photo_filing(path, record, retry=True)

    @app.post("/integration/mentra/photos/{image_id}/discard", tags=["integration"])
    async def discard_photo(image_id: str, body: MentraSessionScope) -> dict[str, Any]:
        path, record = scoped_photo_filing(image_id, body)
        if record["status"] != "failed":
            raise HTTPException(status_code=409, detail="Only a failed photo filing can be discarded")
        record["status"] = "discarded"
        _write_photo_filing(path, record)
        _clear_image_finalize_errors(body.user_id, body.soul_id, record["media_ref"])
        return {"ok": True}

    @app.post(
        "/integration/mentra/session/{session_id}/end",
        tags=["integration"],
    )
    async def mentra_session_end(session_id: str, body: MentraSessionScope) -> dict[str, bool]:
        key = body.soul_id
        async with _lease_lock:
            _expire_leases(time.monotonic())
            active = _leases.get(key)
            if not active:
                _image_finalize_errors.pop((body.user_id, body.soul_id, session_id), None)
                _transcript_conflicts.pop((body.user_id, body.soul_id, session_id), None)
                return {"ok": True}
            if active.sitting_id != session_id or active.user_id != body.user_id:
                raise HTTPException(status_code=409, detail="Another Mentra session is active")
            _leases.pop(key, None)
            _image_finalize_errors.pop((body.user_id, body.soul_id, session_id), None)
            _transcript_conflicts.pop((body.user_id, body.soul_id, session_id), None)
        return {"ok": True}

    @app.post(
        "/integration/mentra/session/{sitting_id}/transcripts/append",
        tags=["integration"],
    )
    async def mentra_transcripts_append(sitting_id: str, request: Request) -> dict[str, Any]:
        if (
            get_storage_dir is None
            or get_soul_lock is None
            or write_conversation_state is None
            or load_turn_state_and_soul_card is None
            or prepare_auto_memorize is None
            or schedule_auto_memorize is None
        ):
            raise HTTPException(status_code=503, detail="Mentra transcript persistence is not configured")
        try:
            raw = await request.json()
            body = MentraTranscriptBatch.model_validate(raw)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid transcript batch") from None

        async with get_soul_lock(body.user_id, body.soul_id):
            await _require_active_lease(
                soul_id=body.soul_id, user_id=body.user_id, sitting_id=sitting_id
            )
            return _publish_transcript_events(
                user_id=body.user_id, soul_id=body.soul_id, sitting_id=sitting_id, events=body.events,
            )
