import json
import os
import sqlite3
from pathlib import Path

import pytest

from app.services import conversation_sources
from app.services import cross_history, state


@pytest.mark.parametrize("error, unavailable", [
    (OSError("source"), True), (FileNotFoundError("source"), True),
    (ValueError("source"), True), (json.JSONDecodeError("source", "", 0), True),
    (sqlite3.DatabaseError("source"), True), (sqlite3.OperationalError("source"), True),
    (sqlite3.ProgrammingError("binding"), False), (sqlite3.InterfaceError("interface"), False),
    (sqlite3.Error("unclassified"), False), (RuntimeError("invariant"), False),
    (TypeError("bug"), False), (KeyError("bug"), False),
])
def test_source_unavailable_error_classification(error, unavailable):
    assert conversation_sources.is_source_unavailable_error(error) is unavailable


@pytest.mark.parametrize("error, unavailable", [
    (FileNotFoundError("missing history"), True),
    (OSError("device error"), False), (PermissionError("access denied"), False),
    (ValueError("schema or parser bug"), False), (json.JSONDecodeError("bad JSON", "", 0), False),
    (sqlite3.OperationalError("no such column: body"), False),
    (sqlite3.OperationalError("database is locked"), False),
    (sqlite3.DatabaseError("malformed database"), False),
    (sqlite3.ProgrammingError("binding"), False), (RuntimeError("invariant"), False),
])
def test_whatsapp_source_error_classification(error, unavailable):
    assert cross_history._whatsapp_source_unavailable("whatsapp:dm:fictional", error) is unavailable


def test_whatsapp_source_native_open_failure_is_unavailable(tmp_path):
    with pytest.raises(sqlite3.OperationalError) as error:
        sqlite3.connect(f"{(tmp_path / 'absent.db').as_uri()}?mode=ro", uri=True)
    assert cross_history._whatsapp_source_unavailable("whatsapp:dm:fictional", error.value)
    assert not (tmp_path / "absent.db").exists()


@pytest.mark.parametrize("name", ["Ardent", "ardent", "Beacon Vale", "星", "A" * 80])
@pytest.mark.parametrize("bold", ["", "*", "**"])
def test_soul_prefix_requires_marker_and_preserves_exact_valid_name(name, bold):
    assert conversation_sources._strip_soul_prefix(f"✦ {bold}{name}{bold}: reply") == (name, "reply")


@pytest.mark.parametrize("body", [
    "Ardent: natural human address", "ardent: natural human address", "[Ardent] human words",
    "*Ardent*: human words", "**Ardent**: human words", "⚕ Ardent: legacy header",
    "✦", "✦ : reply", "✦ Ardent reply", "✦ [Ardent]: reply", "✦ *Ardent: reply",
    "✦ **Ardent*: reply", "✦ Ardent*: reply", "✦ ../Ardent: reply", "✦ CON: reply",
    "✦ Ardent.: reply", "✦ Ardent\x00: reply", "✦ Ardent\n: reply", "✦ " + "星" * 27 + ": reply",
])
def test_soul_prefix_rejects_bare_configured_or_invalid_shapes(body):
    assert conversation_sources._strip_soul_prefix(body) == ("", body)


@pytest.mark.parametrize("reading_soul", ["Ardent", "Beacon"])
def test_bare_soul_address_stays_human_and_stamp_wins(tmp_path, reading_soul):
    path = tmp_path / "web_source.db"
    bodies = ["Ardent: human question", "[Ardent] human words", "**Ardent**: human words",
              "✦ Beacon: stamped Ardent reply", "✦ Ardent: guest words"]
    _write_web_source_db(path, messages=[{
        "msg_key": f"physical-{index}", "timestamp": 100 + index,
        "body": body, "from_me": index != 4, "chat_id": "19990000001@c.us",
    } for index, body in enumerate(bodies)])
    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:19990000001", since_cursor=-1, recent_fallback_messages=0,
        soul_id=reading_soul, web_source_db_path=path,
        assistant_source_speakers={"physical-3": "Ardent"},
    )
    assert [row.get("role") for row in rows[:3]] == ["user"] * 3
    assert [row["content"] for row in rows[:3]] == bodies[:3]
    assert rows[3]["speaker"] == "Ardent"
    assert rows[3].get("role") == ("assistant" if reading_soul == "Ardent" else None)
    assert rows[3]["content"] == "stamped Ardent reply"
    assert rows[4].get("role") is None and rows[4]["content"] == bodies[4]
    assert [row["source_message_id"] for row in rows] == [f"physical-{index}" for index in range(5)]


def test_sql_import_mixed_upload_keeps_registered_modes_and_source_days(tmp_path, monkeypatch):
    import sys
    from datetime import UTC, datetime
    from app import main
    from app.db import sqlite_ensure_conversation_state_schema
    from app.services.payload import _label_owner_messages, _normalize_conversation
    from app.services.segment import _message_happened_at
    from memu.app.memorize_parsing import _extract_message_happened_at_map
    from memu.app.memorize_speakers import _build_speaker_map, _attribute_memory
    from memu.app.memorize import StructuredMemoryEntry
    from memu.utils.conversation import format_grouped_chat_history, format_relative_time_label

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "openalma" / "launcher"))
    import chat_import

    source = tmp_path / "imports.db"
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul", "label": "Kindroid"}
    messages, _, _ = chat_import.normalize_messages([
        {"id": str(i), "role": "user", "name": "TestSpeaker", "content": f"message {i}",
         "timestamp": "2025-01-01T00:30:00+02:00"} for i in range(5)])
    upload = chat_import.store_upload(source, **scope, messages=messages, history_count=2)
    cid = upload["conversation_id"]
    older, _, _ = chat_import.normalize_messages([
        {"id": "older", "role": "assistant", "name": "TestCompanion", "content": "older history", "timestamp": "2024-01-01"}])
    chat_import.store_upload(source, **scope, messages=older, history_count=1)
    monkeypatch.setattr(conversation_sources, "import_source_path", lambda: source)
    assert conversation_sources.import_chat_info(**{**scope, "label": "KINDROID"})["conversation_id"] == cid
    record = {"history_end_index": 2, "memorize_cursor": 0, "stage": "memorize",
              "pending_segment_ids": [], "error": None}
    kwargs = {"user_id": "TestOwner", "soul_id": "TestSoul", "conversation_id": cid,
              "recent_fallback_messages": 0, "import_state": record}
    selected = conversation_sources.load_import_tail(**kwargs, since_cursor=0, historical=True)
    assert [m["source_conversation_index"] for m in selected] == [1]
    record["history_end_index"] = 6
    selected = conversation_sources.load_import_tail(**kwargs, since_cursor=0, historical=True)
    assert [m["source_conversation_index"] for m in selected] == [1, 5]
    current = conversation_sources.load_import_tail(**kwargs, since_cursor=2)
    assert [m["source_conversation_index"] for m in current] == [3, 4]
    floor = conversation_sources.load_import_tail(**{**kwargs, "recent_fallback_messages": 8}, since_cursor=3)
    assert [m["source_conversation_index"] for m in floor] == [2, 3, 4]
    normalized = _normalize_conversation(current)
    assert normalized[0]["app_label"] == "Kindroid" and normalized[0]["source_day"] == "2025-01-01"
    assert normalized[0]["received_at"] == "2024-12-31T22:30:00+00:00"
    with sqlite3.connect(source) as con:
        assert json.loads(con.execute("SELECT raw_json FROM imported_messages WHERE position = 3").fetchone()[0])["id"] == "3"
    assert "import_metadata" not in normalized[0]
    speaker_map = _build_speaker_map(normalized, scope)
    memory = StructuredMemoryEntry("social", "TestSpeaker shared a thought", [], "peer", None, [0], None)
    attributed = _attribute_memory(memory, speaker_map)
    assert attributed.speaker_id is None and attributed.speaker_label is None
    assert normalized[0]["source_owner_id"] == "TestOwner"
    assert speaker_map == {i: ("user:testowner", "TestSpeaker") for i in range(len(normalized))}
    owner_map = _build_speaker_map(_label_owner_messages(normalized, user_id="TestOwner", user_name="TestOwner"), scope)
    owner_memory = _attribute_memory(memory._replace(source_role="user"), owner_map)
    assert owner_memory.speaker_id == "user:testowner" and owner_memory.speaker_label == "TestOwner"
    assert normalized[0]["role"] == "user"
    assert _message_happened_at(normalized[0]).date().isoformat() == "2025-01-01"
    assert _extract_message_happened_at_map(json.dumps(normalized))[0].date().isoformat() == "2025-01-01"
    rendered = format_grouped_chat_history(current, time_label_resolver=lambda value:
        format_relative_time_label(value, now=datetime(2025, 1, 1, 12, tzinfo=UTC)))
    assert "My Kindroid Conversations:" in rendered and "--- today ---" in rendered
    assert "[TestSpeaker] message 3" in rendered and "My SillyTavern" not in rendered

    soul_db = tmp_path / "TestSoul.db"
    with sqlite3.connect(soul_db) as con:
        sqlite_ensure_conversation_state_schema(con)
    state.write_conversation_state(cid, sqlite_current_path=lambda *_: soul_db,
        user_id="TestOwner", soul_id="TestSoul",
        updates={"import_state": record, "digest_cursor": 2, "last_memorize_at": "2025-01-01T00:00:00Z"})
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_: soul_db)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_get_storage_dir", lambda *_: tmp_path)
    from app.services import memorize_endpoint
    chat_dir = memorize_endpoint.resolve_chat_storage_dir(
        tmp_path / "st_chats", "TestOwner", "TestSoul", cid,
    )[0]
    artifacts = chat_dir / "segments"
    artifacts.mkdir(parents=True)
    ordinary_file, historical_file = artifacts / "ordinary.json", artifacts / "historical.json"
    ordinary_file.write_text(json.dumps(current))
    historical_file.write_text(json.dumps([selected[-1]]))
    os.utime(ordinary_file, (10, 10))
    os.utime(historical_file, (20, 20))
    chat_dir.joinpath("manifest.json").write_text(json.dumps({"source": {"conversation_id": cid}}))
    other_dir = memorize_endpoint.resolve_chat_storage_dir(
        tmp_path / "st_chats", "TestOwner", "TestSoul_Work", cid,
    )[0]
    other_dir.joinpath("segments").mkdir(parents=True)
    other_dir.joinpath("manifest.json").write_text(json.dumps({"source": {"conversation_id": cid}}))
    other_dir.joinpath("segments", "other.json").write_text(json.dumps([
        {**current[0], "source_conversation_index": 90},
    ]))
    lookup = {"user_id": "TestOwner", "soul_id": "TestSoul", "conversation_ids": [cid]}
    assert main._latest_saved_segment_display_ranges(**lookup) == {cid: (3, 4)}
    assert memorize_endpoint.find_chat_dir_for_conversation(
        tmp_path / "st_chats", "TestOwner", "TestSoul", cid,
    ) == chat_dir
    chat_dir.joinpath("manifest.json").unlink()
    assert memorize_endpoint.find_chat_dir_for_conversation(
        tmp_path / "st_chats", "TestOwner", "TestSoul", cid,
    ) == chat_dir
    with sqlite3.connect(soul_db) as con:
        con.row_factory = sqlite3.Row
        displayed = cross_history._load_cross_tail_from_sources(con, user_id="TestOwner", soul_id="TestSoul")
        assert [m["source_conversation_index"] for m in displayed] == [2, 3, 4]
        tails = cross_history._load_cross_memorize_tails_from_sources(con, user_id="TestOwner", soul_id="TestSoul")
    assert [m["source_conversation_index"] for m in tails[cid]] == [3, 4]
    payload = main._build_cross_conversation_payload(cid, "TestOwner", "TestSoul", {}, current, 2)
    assert [m["source_conversation_index"] for m in payload["conversation"]] == [3, 4]
    assert payload["_final_cursors"][cid]["cursor"] == 4
    ordinary_file.unlink()
    historical_file.unlink()
    assert main._latest_saved_segment_display_ranges(**lookup) == {}
    artifacts.rmdir()
    chat_dir.rmdir()
    assert memorize_endpoint.find_chat_dir_for_conversation(
        tmp_path / "st_chats", "TestOwner", "TestSoul", cid,
    ) is None
    with pytest.raises(ValueError, match="does not belong"):
        conversation_sources.load_import_tail(**{**kwargs, "soul_id": "OtherSoul"}, since_cursor=-1)
    long, _, _ = chat_import.normalize_messages([
        {"id": f"long-{i}", "role": "user", "content": "word " * 4000, "timestamp": "2024-02-01"}
        for i in range(3)])
    extended = chat_import.store_upload(source, **scope, messages=long, history_count=3)
    record["history_end_index"] = extended["history_end_index"]
    bounded = conversation_sources.load_import_tail(**kwargs, since_cursor=5, historical=True)
    assert [row["source_conversation_index"] for row in bounded] == [6]
    native, _, _ = chat_import.normalize_messages([{
        "id": "native-customer", "meta": {"nature": "Customer", "timestamp": "2025-01-01"},
        "content": {"type": "text", "text": "The owner shared a thought"},
    }])
    native_chat = chat_import.store_upload(source, **scope, messages=native, history_count=0)
    owner_rows = _normalize_conversation(conversation_sources.load_import_tail(
        user_id="TestOwner", soul_id="TestSoul", conversation_id=native_chat["conversation_id"],
        since_cursor=native_chat["messages"][0]["position"] - 1, recent_fallback_messages=0))
    assert owner_rows[0]["name"] == "TestOwner" and owner_rows[0]["source_owner_id"] == "TestOwner"
    owner_map = _build_speaker_map(owner_rows, scope)
    owner_memory = _attribute_memory(memory._replace(source_role="user"), owner_map)
    assert owner_memory.speaker_id == "user:testowner" and owner_memory.speaker_label == "TestOwner"


def test_registered_import_split_survives_source_update_and_filters_live_reads(tmp_path, monkeypatch):
    from app import main
    from app.db import sqlite_ensure_conversation_state_schema

    db_path = tmp_path / "TestSoul.db"
    with sqlite3.connect(db_path) as con:
        sqlite_ensure_conversation_state_schema(con)
    cid = "replika:test-import"
    record = {"history_end_index": 4, "memorize_cursor": 1,
              "pending_segment_ids": [f"{cid}:0-1"], "stage": "consolidation",
              "error": "Historical failure"}
    kwargs = {"storage_dir": tmp_path, "user_id": "TestOwner", "soul_id": "TestSoul",
              "conversation_id": cid, "source_label": "replika"}
    state.write_conversation_state(
        cid, sqlite_current_path=lambda *_: db_path, user_id="TestOwner", soul_id="TestSoul",
        updates={"import_state": record},
    )
    for count in (6, 9):
        conversation_sources.persist_chat_history_snapshot(
            **kwargs, history=[{"role": "user", "content": f"message {i}"} for i in range(count)],
        )
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        loaded = state.conversation_state_from_row(state.conversation_state_row(
            con, cid, user_id="TestOwner", soul_id="TestSoul",
        ))["import_state"]
        assert loaded == record
        live = cross_history._load_cross_tail_from_sources(con, user_id="TestOwner", soul_id="TestSoul")
        pending = cross_history._load_cross_memorize_tails_from_sources(con, user_id="TestOwner", soul_id="TestSoul")[cid]
    assert [row["source_conversation_index"] for row in live] == list(range(4, 9))
    assert [row["source_conversation_index"] for row in pending] == list(range(4, 9))
    history = conversation_sources.load_chat_snapshot_tail(
        **kwargs, since_cursor=1, recent_fallback_messages=0, import_state=loaded, historical=True,
    )
    assert [row["source_conversation_index"] for row in history] == [2, 3]
    other = "chat:other-test"
    state.write_conversation_state(other, sqlite_current_path=lambda *_: db_path,
                                   user_id="TestOwner", soul_id="TestSoul", updates={})
    conversation_sources.persist_chat_history_snapshot(
        storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul", conversation_id=other,
        source_label="sillytavern", history=[{"role": "user", "content": "Other chat"}],
    )
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_: db_path)
    full_history = [{"role": "user", "content": f"message {i}"} for i in range(9)]
    payload = main._build_cross_conversation_payload(cid, "TestOwner", "TestSoul", {}, full_history, -1)
    assert [row["content"] for row in payload["conversation"] if row["source_conversation_id"] == cid] == [
        f"message {i}" for i in range(4, 9)
    ]
    assert [row["content"] for row in payload["conversation"] if row["source_conversation_id"] == other] == ["Other chat"]
    assert payload["_final_cursors"][cid]["cursor"] == 8
    assert payload["_final_cursors"][other]["cursor"] == 0
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 1)
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_kw: True)
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        current = state.conversation_state_from_row(state.conversation_state_row(
            con, cid, user_id="TestOwner", soul_id="TestSoul",
        ))
    _, automatic = main._prepare_auto_memorize(cid, "TestOwner", "TestSoul", {}, current, full_history, dry_run=False)
    assert automatic is not None
    assert [row["content"] for row in automatic["conversation"]] == [row["content"] for row in payload["conversation"]]


def test_atomic_snapshot_blank_speakers_fall_back_to_scope_names(tmp_path: Path) -> None:
    conversation_sources.persist_atomic_history_snapshot(
        storage_dir=tmp_path,
        user_id="Marcos",
        soul_id="Siri",
        conversation_id="chat:atomic-one",
        chat_name="Atomic",
        history=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
    )

    rows = conversation_sources.load_atomic_tail(
        storage_dir=tmp_path,
        user_id="Marcos",
        soul_id="Siri",
        conversation_id="chat:atomic-one",
        since_cursor=-1,
        recent_fallback_messages=0,
    )

    assert [(row["role"], row["speaker"]) for row in rows] == [
        ("user", "Marcos"),
        ("assistant", "Siri"),
    ]


def test_mentra_snapshot_uses_sequence_cursor_and_honest_record_labels(tmp_path: Path) -> None:
    existing_paths = set(tmp_path.iterdir())
    assert conversation_sources.load_mentra_history_snapshot(
        storage_dir=tmp_path, user_id="Fictional User", soul_id="Codexia",
        conversation_id="mentra:test-device",
    ) == []
    assert set(tmp_path.iterdir()) == existing_paths
    history = [
        {
            "event_id": "fictional-sitting:1",
            "sequence": 1,
            "event_kind": "transcript",
            "role": "user",
            "content": "A partial fictional thought.",
            "transcript_status": "interrupted",
            "received_at": "2026-08-23T01:00:00+00:00",
        },
        {
            "event_id": "fictional-sitting:2",
            "sequence": 2,
            "event_kind": "sitting_summary",
            "role": "assistant",
            "content": "I noticed a fictional emotional shift.",
            "received_at": "2026-08-23T01:01:00+00:00",
        },
    ]
    conversation_sources.persist_mentra_history_snapshot(
        storage_dir=tmp_path,
        user_id="Fictional User",
        soul_id="Codexia",
        conversation_id="mentra:test-device",
        history=history,
    )

    rows = conversation_sources.load_mentra_tail(
        storage_dir=tmp_path,
        user_id="Fictional User",
        soul_id="Codexia",
        conversation_id="mentra:test-device",
        since_cursor=0,
        recent_fallback_messages=0,
    )

    assert [row["source_conversation_index"] for row in rows] == [1, 2]
    assert rows[0]["content"].endswith("[interrupted]")
    assert rows[1]["content"].startswith("[End-of-sitting reflection]")
    assert rows[0]["speaker"] == "Fictional User"
    assert rows[1]["speaker"] == "Codexia"
    assert all(row["source_label"] == "mentra" for row in rows)
    assert all(isinstance(row["ts_ms"], int) for row in rows)
    assert (tmp_path / "transcripts").exists()
    assert not (tmp_path / "st_chats").exists()
    snapshot_path = next((tmp_path / "transcripts").rglob("latest_history.json"))
    envelope = json.loads(snapshot_path.read_text())
    assert envelope["updated_at"].endswith("Z")
    envelope["history"][0]["received_at"] = "not-a-date"
    snapshot_path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="invalid received_at"):
        conversation_sources.load_mentra_tail(
            storage_dir=tmp_path, user_id="Fictional User", soul_id="Codexia",
            conversation_id="mentra:test-device", since_cursor=0, recent_fallback_messages=0,
        )


@pytest.mark.parametrize("reader", [
    conversation_sources.load_mentra_history_snapshot, conversation_sources.load_mentra_tail,
])
@pytest.mark.parametrize("damage", [
    None, [],
    {"conversation_id": "mentra:other"}, {"user_id": "OtherOwner"},
    {"soul_id": "OtherSoul"}, {"source_label": "atomic"},
    {"user_id": None}, {"soul_id": None},
    {"history": None}, {"history": {}}, {"history": ["invalid row"]},
])
def test_mentra_readers_reject_invalid_scoped_snapshots(tmp_path, reader, damage):
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul",
                 conversation_id="mentra:iris")
    conversation_sources.persist_mentra_history_snapshot(**scope, history=[])
    path = next((tmp_path / "transcripts").rglob("latest_history.json"))
    raw = json.loads(path.read_text())
    if isinstance(damage, dict):
        raw.update(damage)
    else:
        raw = damage
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    tail_args = {"since_cursor": -1, "recent_fallback_messages": 0} if reader is conversation_sources.load_mentra_tail else {}
    with pytest.raises(ValueError, match="mentra snapshot"):
        reader(**scope, **tail_args)
    assert path.read_bytes() == before


@pytest.mark.parametrize("reader", [
    conversation_sources.load_mentra_history_snapshot, conversation_sources.load_mentra_tail,
])
def test_mentra_readers_preserve_missing_empty_and_programming_error_semantics(tmp_path, monkeypatch, reader):
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul",
                 conversation_id="mentra:iris")
    tail_args = {"since_cursor": -1, "recent_fallback_messages": 0} if reader is conversation_sources.load_mentra_tail else {}
    before = set(tmp_path.iterdir())
    assert reader(**scope, **tail_args) == []
    assert set(tmp_path.iterdir()) == before
    conversation_sources.persist_mentra_history_snapshot(**scope, history=[])
    assert reader(**scope, **tail_args) == []
    error = RuntimeError("Fictional reader invariant failure")
    def broken_read(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(Path, "read_text", broken_read)
    with pytest.raises(RuntimeError) as raised:
        reader(**scope, **tail_args)
    assert raised.value is error


def test_mentra_storage_dir_stays_with_openalma_apps() -> None:
    expected = Path(__file__).resolve().parents[2] / "openalma" / "mentra"
    assert conversation_sources.mentra_storage_dir() == expected


@pytest.mark.parametrize("reader", [
    conversation_sources.load_mentra_history_snapshot, conversation_sources.load_mentra_tail,
])
@pytest.mark.parametrize("remove_directory", [False, True])
def test_mentra_readers_refuse_lost_published_history(tmp_path, reader, remove_directory):
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul",
                 conversation_id="mentra:iris")
    tail_args = {"since_cursor": -1, "recent_fallback_messages": 0} if reader is conversation_sources.load_mentra_tail else {}
    conversation_sources.persist_mentra_history_snapshot(**scope, history=[])
    path = next((tmp_path / "transcripts").rglob("latest_history.json"))
    saved = path.read_bytes()
    path.unlink()
    if remove_directory:
        path.parent.rmdir()
    before = set(tmp_path.rglob("*"))
    with pytest.raises(FileNotFoundError, match="Published mentra snapshot missing"):
        reader(**scope, **tail_args)
    assert set(tmp_path.rglob("*")) == before
    assert reader(**{**scope, "soul_id": "OtherSoul"}, **tail_args) == []
    assert reader(**{**scope, "user_id": "OtherOwner"}, **tail_args) == []
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(saved)
    assert reader(**scope, **tail_args) == []


@pytest.mark.parametrize("damage", ['{', '{}', 'unreadable'])
def test_mentra_missing_snapshot_does_not_ignore_bad_publication_evidence(tmp_path, monkeypatch, damage):
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul",
                 conversation_id="mentra:iris")
    conversation_sources.persist_mentra_history_snapshot(**scope, history=[])
    next((tmp_path / "transcripts").rglob("latest_history.json")).unlink()
    receipt = next((tmp_path / "transcripts" / ".published").glob("*.json"))
    receipt.write_text(damage)
    read_text = Path.read_text
    def read(path, *args, **kwargs):
        if path == receipt and damage == 'unreadable':
            raise PermissionError("Fictional publication read failure")
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(PermissionError if damage == 'unreadable' else ValueError):
        conversation_sources.load_mentra_history_snapshot(**scope)
    assert read_text(receipt) == damage


def test_mentra_readers_do_not_backfill_publication_evidence(tmp_path):
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul",
                 conversation_id="mentra:iris")
    conversation_sources.persist_chat_history_snapshot(**scope, history=[], source_label="mentra")
    before = set(tmp_path.rglob("*"))
    assert conversation_sources.load_mentra_history_snapshot(**scope) == []
    assert conversation_sources.load_mentra_tail(**scope, since_cursor=-1, recent_fallback_messages=0) == []
    assert set(tmp_path.rglob("*")) == before
    assert not (tmp_path / "transcripts" / ".published").exists()


def test_mentra_storage_dir_can_be_created_on_first_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_source = (
        tmp_path / "mcp-memu-server" / "app" / "services" / "conversation_sources.py"
    )
    monkeypatch.setattr(conversation_sources, "__file__", str(fake_source))

    assert conversation_sources.mentra_storage_dir() == tmp_path / "openalma" / "mentra"
    assert not (tmp_path / "openalma").exists()


def test_mentra_snapshot_replace_failure_keeps_prior_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = {
        "storage_dir": tmp_path,
        "user_id": "Fictional User",
        "soul_id": "Codexia",
        "conversation_id": "mentra:test-device",
    }
    first = [{
        "event_id": "fictional-sitting:1",
        "sequence": 1,
        "event_kind": "transcript",
        "role": "user",
        "content": "First fictional line.",
        "transcript_status": "complete",
        "received_at": "2026-08-23T01:00:00+00:00",
    }]
    conversation_sources.persist_mentra_history_snapshot(**kwargs, history=first)
    receipt = next((tmp_path / "transcripts" / ".published").glob("*.json"))
    saved_receipt = receipt.read_bytes()
    monkeypatch.setattr(
        conversation_sources.os,
        "replace",
        lambda *_args: (_ for _ in ()).throw(OSError("fictional replace failure")),
    )

    with pytest.raises(OSError, match="fictional replace failure"):
        conversation_sources.persist_mentra_history_snapshot(
            **kwargs,
            history=[*first, {**first[0], "sequence": 2}],
        )

    assert conversation_sources.load_mentra_history_snapshot(**kwargs) == first
    assert receipt.read_bytes() == saved_receipt


def test_hermes_base_defaults_to_channels_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("CHANNELS_HOME", str(tmp_path))

    assert conversation_sources._hermes_base() == tmp_path.resolve()


def _write_sessions_table(path: Path, rows: list[tuple[str, str | None]]) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, parent_session_id TEXT)"
        )
        con.executemany(
            "INSERT OR REPLACE INTO sessions (id, parent_session_id) VALUES (?, ?)",
            rows,
        )
        con.commit()
    finally:
        con.close()


def _write_web_source_db(path: Path, *, messages: list[dict], contacts: list[dict] | None = None) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(
            """
            CREATE TABLE whatsapp_messages (
              msg_key TEXT PRIMARY KEY,
              chat_id TEXT NOT NULL,
              chat_local_id TEXT NOT NULL,
              from_me INTEGER NOT NULL,
              timestamp INTEGER NOT NULL,
              type TEXT NOT NULL,
              body TEXT,
              author_id TEXT,
              author_local_id TEXT,
              from_id TEXT,
              from_local_id TEXT,
              to_id TEXT,
              to_local_id TEXT,
              has_media INTEGER NOT NULL DEFAULT 0,
              media_placeholder TEXT,
              ack INTEGER,
              revoked INTEGER NOT NULL DEFAULT 0,
              revoke_source TEXT,
              source TEXT NOT NULL,
              first_seen_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL,
              raw_json TEXT NOT NULL,
              reactions TEXT
            );
            CREATE TABLE whatsapp_contacts (
              contact_id TEXT PRIMARY KEY,
              contact_local_id TEXT NOT NULL,
              name TEXT,
              short_name TEXT,
              push_name TEXT,
              verified_name TEXT,
              is_me INTEGER NOT NULL DEFAULT 0,
              is_user INTEGER NOT NULL DEFAULT 0,
              is_group INTEGER NOT NULL DEFAULT 0,
              raw_json TEXT,
              updated_at INTEGER NOT NULL
            );
            """
        )
        for contact in contacts or []:
            con.execute(
                """
                INSERT INTO whatsapp_contacts (
                  contact_id, contact_local_id, name, short_name, push_name, verified_name, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    contact["contact_id"],
                    contact["contact_local_id"],
                    contact.get("name"),
                    contact.get("short_name"),
                    contact.get("push_name"),
                    contact.get("verified_name"),
                ),
            )
        for msg in messages:
            chat_id = msg.get("chat_id", "15133278228@c.us")
            from_id = msg.get("from_id", "15133278228@c.us")
            author_id = msg.get("author_id")
            timestamp = int(msg["timestamp"])
            con.execute(
                """
                INSERT INTO whatsapp_messages (
                  msg_key, chat_id, chat_local_id, from_me, timestamp, type, body,
                  author_id, author_local_id, from_id, from_local_id, to_id, to_local_id,
                  has_media, revoked, source, first_seen_at, updated_at, raw_json, reactions
                ) VALUES (?, ?, ?, ?, ?, 'chat', ?, ?, '', ?, '', null, '', 0, ?, 'test', ?, ?, '{}', ?)
                """,
                (
                    msg["msg_key"],
                    chat_id,
                    chat_id.split("@", 1)[0],
                    int(bool(msg.get("from_me"))),
                    timestamp,
                    msg.get("body", ""),
                    author_id,
                    from_id,
                    int(bool(msg.get("revoked"))),
                    timestamp,
                    timestamp,
                    msg.get("reactions"),
                ),
            )
        con.commit()
    finally:
        con.close()


@pytest.mark.parametrize(
    ("indices", "cursor", "include_floor_without_new", "expected"),
    [
        ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 10, False, [20, 30, 40, 50, 60, 70, 80, 90, 100]),
        ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 80, False, [30, 40, 50, 60, 70, 80, 90, 100]),
        ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 100, True, [30, 40, 50, 60, 70, 80, 90, 100]),
        ([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 100, False, []),
        ([10, 20, 30], -1, True, [10, 20, 30]),
        ([10, 20, 30], 30, True, [10, 20, 30]),
    ],
)
def test_slice_tail_with_floor_sparse_indices(
    indices: list[int],
    cursor: int,
    include_floor_without_new: bool,
    expected: list[int],
) -> None:
    rows = [{"source_conversation_index": index} for index in indices]

    tail = conversation_sources.slice_tail_with_floor(
        rows,
        since_cursor=cursor,
        recent_fallback_messages=8,
        include_floor_without_new=include_floor_without_new,
    )

    assert [row["source_conversation_index"] for row in tail] == expected


def test_load_whatsapp_web_source_tail_floors_sparse_chat_rows_without_new(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    messages = []
    for index in range(10):
        messages.extend(
            [
                {"msg_key": f"target-{index}", "timestamp": 100 + index * 2, "body": f"target {index}"},
                {
                    "msg_key": f"other-{index}",
                    "chat_id": "99999999999@c.us",
                    "from_id": "99999999999@c.us",
                    "timestamp": 101 + index * 2,
                    "body": f"other {index}",
                },
            ]
        )
    _write_web_source_db(web_db, messages=messages)

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=20,
        recent_fallback_messages=8,
        soul_id="Siri",
        web_source_db_path=web_db,
        include_floor_without_new=True,
    )

    assert [row["content"] for row in rows] == [f"target {index}" for index in range(2, 10)]
    assert [row["source_conversation_index"] for row in rows] == [5, 7, 9, 11, 13, 15, 17, 19]


def test_web_source_cursor_resolves_rebuild_and_missing_key_floor(tmp_path: Path) -> None:
    conversation_id = "whatsapp:dm:15133278228@c.us"
    original = tmp_path / "original.db"
    rebuilt = tmp_path / "rebuilt.db"
    _write_web_source_db(
        original,
        messages=[{"msg_key": "checkpoint", "timestamp": 100}],
    )
    _write_web_source_db(
        rebuilt,
        messages=[
            {"msg_key": "filler", "timestamp": 99},
            {"msg_key": "checkpoint", "timestamp": 100, "revoked": 1},
        ],
    )

    original_rowid, _ = conversation_sources.resolve_whatsapp_web_source_cursor(
        conversation_id, 1, "checkpoint", 100, original, rolling=False
    )
    rebuilt_rowid, floor = conversation_sources.resolve_whatsapp_web_source_cursor(
        conversation_id, original_rowid, "checkpoint", 100, rebuilt, rolling=False
    )
    assert (original_rowid, rebuilt_rowid, floor) == (1, 2, None)
    assert conversation_sources.resolve_whatsapp_web_source_cursor(
        conversation_id, rebuilt_rowid, "missing", 100, rebuilt, rolling=False
    ) == (-1, 100)
    assert conversation_sources.resolve_whatsapp_web_source_cursor(
        conversation_id, rebuilt_rowid, "missing", 100, rebuilt, rolling=True
    ) == (0, 100)
    assert conversation_sources.resolve_whatsapp_web_source_cursor(
        conversation_id, 7, None, None, rebuilt, rolling=False
    ) == (7, None)


def test_web_source_cursor_missing_db_does_not_create_empty_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError, match="web_source db missing"):
        conversation_sources.resolve_whatsapp_web_source_cursor(
            "whatsapp:dm:15133278228@c.us",
            1,
            "checkpoint",
            100,
            db_path,
            rolling=False,
        )
    assert not db_path.exists()


@pytest.mark.parametrize("requested", ["fictional-phone@c.us", "fictional-lid@lid"])
@pytest.mark.parametrize("mixed", [False, True])
def test_whatsapp_dm_aliases_share_history_checkpoints_and_speaker_evidence(tmp_path, monkeypatch, requested, mixed):
    from app import main
    phone, lid = "fictional-phone@c.us", "fictional-lid@lid"
    alternate = lid if requested == phone else phone
    session = tmp_path / "whatsapp" / "session"
    session.mkdir(parents=True)
    (session / "lid-mapping-fictional-lid.json").write_text(json.dumps("fictional-phone"))
    (session / "lid-mapping-fictional-phone_reverse.json").write_text(json.dumps("fictional-lid"))
    (session / "lid-mapping-fictional-group.json").write_text(json.dumps("fictional-phone"))
    web = tmp_path / "web_source.db"
    peers = [(phone, "peer-phone"), (lid, "peer-lid")] if mixed else [(alternate, "peer-alternate")]
    messages = [{"msg_key": key, "timestamp": 100 + index, "body": key, "chat_id": jid, "from_id": jid}
                for index, (jid, key) in enumerate(peers)]
    messages.append({"msg_key": "SENT-ID", "timestamp": 103, "body": "A saved Soul reply",
                     "chat_id": alternate, "from_id": alternate, "from_me": True})
    _write_web_source_db(web, messages=[
        {"msg_key": "unrelated", "timestamp": 99, "body": "Other DM", "chat_id": "unrelated@lid", "from_id": "unrelated@lid"},
        *messages,
        {"msg_key": "group", "timestamp": 104, "body": "Group", "chat_id": "fictional-group@g.us", "from_id": phone},
    ])
    sessions, channels = tmp_path / "sessions.json", tmp_path / "channels.db"
    sessions.write_text(json.dumps({"agent:main:whatsapp:dm:fictional-phone": {
        "session_id": "alias-session", "platform": "whatsapp",
        "origin": {"chat_type": "dm", "chat_id": phone}}}))
    _write_sessions_table(channels, [("alias-session", None)])
    with sqlite3.connect(channels) as con:
        con.execute("CREATE TABLE messages (session_id TEXT, role TEXT, source_message_id TEXT, sender_id TEXT, sender_name TEXT)")
        con.execute("INSERT INTO messages VALUES (?, 'assistant', ?, ?, ?)",
                    ("alias-session", "SENT-ID", "soul:TestSoul", "TestSoul"))
    cid = "whatsapp:dm:" + requested
    speakers = conversation_sources.load_whatsapp_assistant_source_speakers(
        conversation_id=cid, hermes_home=tmp_path, sessions_index_path=sessions, state_db_path=channels)
    assert speakers == {"SENT-ID": "TestSoul"}
    kwargs = dict(conversation_id=cid, hermes_home=tmp_path, web_source_db_path=web,
                  soul_id="TestSoul", assistant_source_speakers=speakers)
    rows = conversation_sources.load_whatsapp_web_source_tail(**kwargs, since_cursor=-1, recent_fallback_messages=0)
    expected = [row["msg_key"] for row in messages]
    assert [row["source_message_id"] for row in rows] == expected
    assert all(row["source_conversation_id"] == cid for row in rows)
    assert rows[-1]["role"] == "assistant" and rows[-1]["speaker"] == "TestSoul"
    checkpoint = conversation_sources.whatsapp_web_source_message_rowid(
        cid, expected[0], hermes_home=tmp_path, web_source_db_path=web)
    assert checkpoint == rows[0]["source_conversation_index"] == 2
    assert [row["source_message_id"] for row in conversation_sources.load_whatsapp_web_source_tail_after_rowid(
        **kwargs, after_rowid=checkpoint)] == expected[1:]
    assert [row["source_message_id"] for row in conversation_sources.load_whatsapp_web_source_tail(
        **kwargs, since_cursor=checkpoint, recent_fallback_messages=0)] == expected[1:]
    assert [row["source_message_id"] for row in conversation_sources.load_whatsapp_web_source_tail(
        **{**kwargs, "conversation_id": "whatsapp:group:fictional-group@g.us"},
        since_cursor=-1, recent_fallback_messages=0)] == ["group"]
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    soul_db = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_kw: soul_db)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, tmp_path, sessions, channels))
    monkeypatch.setattr(main, "_resolve_whatsapp_web_source_config", lambda: web)
    main._write_conversation_state(cid, **scope, updates={})
    with sqlite3.connect(soul_db) as con:
        con.row_factory = sqlite3.Row
        tails = cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True)
    assert [row["source_message_id"] for row in tails[cid]] == expected
    assert tails[cid][-1]["role"] == "assistant"


def test_load_whatsapp_web_source_tail_splits_soul_prefix_and_uses_contacts(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        contacts=[
            {
                "contact_id": "15133278228@c.us",
                "contact_local_id": "15133278228",
                "name": "Fictional Friend",
                "short_name": "Fictional Friend",
            },
            {
                "contact_id": "140063262396533@lid",
                "contact_local_id": "140063262396533",
                "name": "+1 (555) 000-1111",
                "push_name": "Test Owner",
            }
        ],
        messages=[
            {
                "msg_key": "old",
                "timestamp": 99,
                "body": "before active_since",
                "author_id": "140063262396533@lid",
                "from_id": "140063262396533@lid",
            },
            {
                "msg_key": "inbound",
                "timestamp": 100,
                "body": "hi Siri",
                "author_id": "140063262396533:18@lid",
                "from_id": "140063262396533:18@lid",
                "from_me": True,
            },
            {
                "msg_key": "siri",
                "timestamp": 101,
                "body": "✦ *Siri*: hi back",
                "from_me": True,
                "from_id": "15133278228@c.us",
            },
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
        min_timestamp=100,
    )

    assert [(row.get("role"), row["speaker"], row["content"]) for row in rows] == [
        ("user", "Test Owner", "hi Siri"),
        ("assistant", "Siri", "hi back"),
    ]
    assert {row["chat_name"] for row in rows} == {"Fictional Friend"}
    assert [row["source_conversation_index"] for row in rows] == [2, 3]


def test_whatsapp_tail_projects_one_source_ref_for_phone_and_lid_aliases(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    phone_jid = "15550001111@c.us"
    lid_jid = "111111111111111@lid"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "phone",
                "timestamp": 100,
                "body": "from phone identity",
                "chat_id": "123456789@g.us",
                "author_id": phone_jid,
                "from_id": "123456789@g.us",
            },
            {
                "msg_key": "lid",
                "timestamp": 101,
                "body": "from lid identity",
                "chat_id": "123456789@g.us",
                "author_id": lid_jid,
                "from_id": "123456789@g.us",
            },
            {
                "msg_key": "owner",
                "timestamp": 102,
                "body": "account owner",
                "chat_id": "123456789@g.us",
                "from_me": True,
            },
            {
                "msg_key": "soul-message-id",
                "timestamp": 103,
                "body": "soul reply",
                "chat_id": "123456789@g.us",
                "from_me": True,
            },
        ],
    )
    (tmp_path / "contact_store.json").write_text(
        json.dumps({
            "version": 1,
            "contacts": {
                lid_jid: {"preferred_jid": lid_jid, "aliases": [phone_jid, lid_jid]},
            },
        }),
        encoding="utf-8",
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:group:123456789@g.us",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="TestSoul",
        web_source_db_path=web_db,
        assistant_source_speakers={"soul-message-id": "TestSoul"},
    )

    assert [row.get("source_ref") for row in rows] == [
        f"whatsapp:{lid_jid}",
        f"whatsapp:{lid_jid}",
        None,
        None,
    ]

    dm_db = tmp_path / "dm_web_source.db"
    _write_web_source_db(
        dm_db,
        messages=[
            {
                "msg_key": "dm",
                "timestamp": 100,
                "body": "from a direct message",
                "chat_id": phone_jid,
                "from_id": phone_jid,
            },
        ],
    )
    dm_rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id=f"whatsapp:dm:{phone_jid}",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="TestSoul",
        web_source_db_path=dm_db,
    )
    assert [row.get("source_ref") for row in dm_rows] == [f"whatsapp:{lid_jid}"]


def test_load_whatsapp_web_source_tail_after_rowid_uses_monotonic_cursor(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {"msg_key": "one", "timestamp": 100, "body": "one"},
            {"msg_key": "two", "timestamp": 101, "body": "two"},
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail_after_rowid(
        conversation_id="whatsapp:dm:15133278228",
        after_rowid=1,
        soul_id="Siri",
        web_source_db_path=web_db,
    )

    assert [row["content"] for row in rows] == ["two"]
    assert rows[0]["source_conversation_index"] == 2


def test_load_whatsapp_web_source_tail_does_not_require_matching_prefix(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "from-me-no-prefix",
                "timestamp": 100,
                "body": "plain from me",
                "from_me": True,
            },
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
    )

    assert [(row.get("role"), row["content"]) for row in rows] == [("user", "plain from me")]


def test_load_whatsapp_web_source_tail_uses_assistant_source_speakers(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "true_15133278228_c_us_SENT-ID",
                "timestamp": 100,
                "body": "plain sent reply",
                "from_me": True,
            },
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Ardent",
        web_source_db_path=web_db,
        assistant_source_speakers={"SENT-ID": "Ardent"},
    )

    assert [(row["role"], row["speaker"], row["content"]) for row in rows] == [
        ("assistant", "Ardent", "plain sent reply")
    ]


@pytest.mark.parametrize("caption_prefix", ["✦ Beacon: ", "✦ *Beacon*: ", "✦ **Beacon**: "])
def test_whatsapp_soul_switch_keeps_speakers_across_readers(tmp_path, monkeypatch, caption_prefix):
    from app import main
    from app.db import sqlite_ensure_conversation_state_schema
    from app.services.payload import _normalize_conversation
    from memu.app.memorize import StructuredMemoryEntry
    from memu.app.memorize_speakers import _attribute_memory, _build_speaker_map
    from memu.utils.conversation import format_grouped_chat_history

    cid = "whatsapp:dm:19990000001"
    sessions = tmp_path / "sessions.json"
    sessions.write_text(json.dumps({"agent:main:whatsapp:dm:19990000001": {
        "session_id": "current", "platform": "whatsapp", "origin": {
            "platform": "whatsapp", "chat_type": "dm", "chat_id": "19990000001@s.whatsapp.net"}}}))
    channels = tmp_path / "state.db"
    with sqlite3.connect(channels) as con:
        con.executescript("CREATE TABLE sessions (id TEXT, parent_session_id TEXT);"
                         "CREATE TABLE souls (soul_id TEXT, active_since REAL);"
                         "CREATE TABLE messages (session_id TEXT, role TEXT, source_message_id TEXT, "
                         "sender_id TEXT, sender_name TEXT);")
        con.executemany("INSERT INTO sessions VALUES (?, ?)", [("current", "previous"), ("previous", None)])
        con.execute("INSERT INTO souls VALUES ('Ardent', 100)")
        con.executemany("INSERT INTO messages VALUES (?, 'assistant', ?, ?, ?)", [
            ("previous", "A1", "soul:Ardent", "Ardent"),
            ("current", "B1", "soul:Beacon", "Beacon"),
            ("current", "B2", "soul:Beacon", None),
            ("current", "A2", "soul:Ardent", None),
            ("current", "UNKNOWN", None, None),
        ])
    web = tmp_path / "web_source.db"
    texts = ["owner message", "first A", "✦ *Ardent*: first B", "middle B fragment", caption_prefix + "B caption", "A returns",
             "unidentified assistant", "✦ *Ardent*: quoted prefix from contact"]
    keys = ["OWNER", "A1", "B1", "B2", "B3", "A2", "UNKNOWN", "INBOUND"]
    _write_web_source_db(web, messages=[{
        "msg_key": "true_19990000001_c_us_" + key, "timestamp": 100 + i,
        "body": text, "from_me": key != "INBOUND", "chat_id": "19990000001@c.us",
        "from_id": "19990000002@c.us",
    } for i, (key, text) in enumerate(zip(keys, texts))], contacts=[{
        "contact_id": "19990000002@c.us", "contact_local_id": "19990000002", "name": "Orion"}])
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, tmp_path, sessions, channels))
    monkeypatch.setattr(main, "_resolve_whatsapp_web_source_config", lambda: web)

    live = main._load_current_whatsapp_history_from_source(cid, "Ardent", active_since=100)
    background = main._load_background_rollup_tail(conversation_id=cid, user_id="Orion", soul_id="Ardent",
                                                  rolling_summary_cursor_id=0)
    memorize = main._load_tail_for_source_conversation(
        conversation_id=cid, user_id="Orion", soul_id="Ardent", since_cursor=-1,
        recent_fallback_messages=0, storage_dir=tmp_path, hermes_home_path=tmp_path,
        sessions_index_path=sessions, state_db_path=channels)
    scope_db = tmp_path / "Ardent.db"
    with sqlite3.connect(scope_db) as con:
        sqlite_ensure_conversation_state_schema(con)
    state.write_conversation_state(cid, sqlite_current_path=lambda *_: scope_db,
                                   user_id="Orion", soul_id="Ardent", updates={"memorize_chat": False})
    with sqlite3.connect(scope_db) as con:
        con.row_factory = sqlite3.Row
        cross_background = main._load_cross_memorize_tails_from_sources(con, user_id="Orion", soul_id="Ardent")[cid]
    for rows in (live, background, memorize, cross_background):
        assert [row.get("role") for row in rows] == ["user", "assistant", None, None, None, "assistant", None, None]
        assert [row["speaker"] for row in rows[:6]] == ["Orion", "Ardent", "Beacon", "Beacon", "Beacon", "Ardent"]
        assert rows[4]["content"] == "B caption"
        assert [row["source_conversation_index"] for row in rows] == list(range(1, 9))
        assert [row["source_message_id"] for row in rows] == ["true_19990000001_c_us_" + key for key in keys]
        rendered = format_grouped_chat_history(rows, soul_name="Ardent")
        assert "[Beacon] first B" in rendered and "[Beacon] middle B fragment" in rendered
        assert "[Ardent] A returns" in rendered and "[Orion] owner message" in rendered
        normalized = _normalize_conversation(rows)
        scope = {"user_id": "Orion", "soul_id": "Ardent"}
        speaker_map = _build_speaker_map(normalized, scope)
        assert speaker_map[0] == ("user:orion", "Orion")
        assert speaker_map[1] == ("soul:ardent", "Ardent")
        assert all(speaker_map[i] == ("", "Beacon") for i in (2, 3, 4))
        memory = StructuredMemoryEntry("social", "Beacon replied", [], "peer", None, [2, 3, 4], None)
        attributed = _attribute_memory(memory, speaker_map)
        assert attributed.speaker_id is None and attributed.speaker_label is None

    # Floors retain the switched-Soul period; rowid summaries resume without renumbering.
    speakers = conversation_sources.load_whatsapp_assistant_source_speakers(
        conversation_id=cid, sessions_index_path=sessions, state_db_path=channels)
    kwargs = dict(conversation_id=cid, soul_id="Ardent",
                  web_source_db_path=web, assistant_source_speakers=speakers)
    floor = conversation_sources.load_whatsapp_web_source_tail(
        **kwargs, since_cursor=8, recent_fallback_messages=8, include_floor_without_new=True)
    assert [row["source_conversation_index"] for row in floor] == list(range(1, 9))
    resumed = conversation_sources.load_whatsapp_web_source_tail_after_rowid(**kwargs, after_rowid=3)
    assert [row["source_conversation_index"] for row in resumed] == list(range(4, 9))


def test_load_whatsapp_web_source_tail_does_not_substring_match_assistant_ids(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "true_15133278228_c_us_prefix-SENT-ID-suffix",
                "timestamp": 100,
                "body": "human sent from linked device",
                "from_me": True,
            },
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
        assistant_source_speakers={"SENT-ID": "Ardent"},
    )

    assert [(row.get("role"), row["speaker"], row["content"]) for row in rows] == [
        ("user", "15133278228", "human sent from linked device")
    ]


def test_load_whatsapp_web_source_tail_filters_gateway_notices(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "notice",
                "timestamp": 100,
                "body": "✦ *Siri*: ⚠️ Gateway shutting down — Your current task will be interrupted.",
                "from_me": True,
            },
            {
                "msg_key": "memu-error",
                "timestamp": 100.5,
                "body": "✦ *Siri*: memU turn failed: memU request failed: <urlopen error [Errno 111] Connection refused>",
                "from_me": True,
            },
            {"msg_key": "real", "timestamp": 101, "body": "real message"},
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
    )

    assert [row["content"] for row in rows] == ["real message"]


def test_load_whatsapp_web_source_tail_omits_revoked_rows(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {"msg_key": "deleted", "timestamp": 100, "body": "deleted message"},
            {"msg_key": "kept", "timestamp": 101, "body": "kept message"},
        ],
    )
    con = sqlite3.connect(web_db)
    try:
        con.execute("UPDATE whatsapp_messages SET revoked = 1 WHERE msg_key = 'deleted'")
        con.commit()
    finally:
        con.close()

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Echo",
        web_source_db_path=web_db,
    )

    assert [row["content"] for row in rows] == ["kept message"]


def test_load_whatsapp_assistant_source_speakers_reads_state_db(tmp_path: Path) -> None:
    sessions_path = tmp_path / "sessions.json"
    state_db_path = tmp_path / "state.db"
    sessions_path.write_text(
        json.dumps(
            {
                "agent:main:whatsapp:dm:15133278228": {
                    "session_id": "s1",
                    "platform": "whatsapp",
                    "origin": {
                        "platform": "whatsapp",
                        "chat_type": "dm",
                        "chat_id": "15133278228@s.whatsapp.net",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    con = sqlite3.connect(state_db_path)
    try:
        con.execute(
            "CREATE TABLE messages ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, "
            "content TEXT, source_message_id TEXT, sender_id TEXT, sender_name TEXT)"
        )
        con.executemany(
            "INSERT INTO messages (session_id, role, content, source_message_id, sender_id, sender_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("s1", "assistant", "sent", "SENT-ID", "soul:Beacon", "Beacon"),
                ("s1", "assistant", "id-only", "ID-ONLY", "soul:Beacon", None),
                ("s1", "assistant", "unknown", "UNKNOWN-ID", None, None),
                ("s1", "user", "inbound", "USER-ID", "Orion", "Orion"),
            ],
        )
        con.commit()
    finally:
        con.close()

    assert conversation_sources.load_whatsapp_assistant_source_speakers(
        conversation_id="whatsapp:dm:15133278228",
        sessions_index_path=sessions_path,
        state_db_path=state_db_path,
    ) == {"SENT-ID": "Beacon", "ID-ONLY": "Beacon", "UNKNOWN-ID": ""}


def test_load_soul_active_since_reads_channels_state_db(tmp_path: Path) -> None:
    state_db_path = tmp_path / "state.db"
    con = sqlite3.connect(state_db_path)
    try:
        con.execute("CREATE TABLE souls (soul_id TEXT PRIMARY KEY, active_since REAL NOT NULL)")
        con.execute(
            "INSERT INTO souls (soul_id, active_since) VALUES (?, ?)",
            ("Siri", 100.0),
        )
        con.commit()
    finally:
        con.close()

    assert (
        conversation_sources.load_soul_active_since(
            soul_id="Siri",
            state_db_path=state_db_path,
        )
        == 100.0
    )
    assert conversation_sources.load_soul_active_since(soul_id="Echo", state_db_path=state_db_path) is None


@pytest.mark.parametrize("raw", [[], "invalid", None])
def test_sessions_index_rejects_non_object_source_data(tmp_path: Path, raw) -> None:
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sessions index must be an object"):
        conversation_sources._load_sessions_index(path)


@pytest.mark.parametrize("raw, message", [
    ([], "contacts object"), ({"contacts": []}, "contacts object"),
    ({"contacts": {"one": []}}, "invalid contact"),
    ({"contacts": {"one": {"preferred_jid": "15550000001@c.us", "aliases": "bad"}}}, "aliases must be a list"),
    ({"contacts": {
        "one": {"preferred_jid": "15550000001@c.us", "aliases": ["shared@lid"]},
        "two": {"preferred_jid": "15550000002@c.us", "aliases": ["shared@lid"]},
    }}, "multiple preferred JIDs"),
])
def test_contact_store_rejects_invalid_external_source_data(tmp_path: Path, raw, message) -> None:
    (tmp_path / "contact_store.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        conversation_sources._load_whatsapp_source_ref_map(tmp_path / "web_source.db")


def test_load_soul_active_since_rejects_invalid_existing_value(tmp_path: Path) -> None:
    state_db_path = tmp_path / "state.db"
    con = sqlite3.connect(state_db_path)
    try:
        con.execute("CREATE TABLE souls (soul_id TEXT PRIMARY KEY, active_since REAL NOT NULL)")
        con.execute(
            "INSERT INTO souls (soul_id, active_since) VALUES (?, ?)",
            ("TestSoul", "2026-06-03T00:00:00Z"),
        )
        con.commit()
    finally:
        con.close()

    with pytest.raises(ValueError, match="invalid active_since"):
        conversation_sources.load_soul_active_since(
            soul_id="TestSoul",
            state_db_path=state_db_path,
        )


def test_sillytavern_snapshot_round_trip_with_floor(tmp_path: Path) -> None:
    storage_dir = tmp_path / "resources"
    conversation_sources.persist_sillytavern_history_snapshot(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-a",
        history=[{"role": "user", "name": "Marcos", "content": f"msg-{i}"} for i in range(10)],
        chat_name="Echo",
    )

    rows = conversation_sources.load_sillytavern_tail(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-a",
        since_cursor=8,
        recent_fallback_messages=8,
    )
    assert [row["content"] for row in rows] == [f"msg-{i}" for i in range(2, 10)]
    assert all(row["source_label"] == "sillytavern" for row in rows)
    assert all(row["chat_name"] == "Echo" for row in rows)


def test_sillytavern_retirement_preserves_rows_and_decodes_tail_once(tmp_path, monkeypatch):
    scope = {"storage_dir": tmp_path, "user_id": "TestOwner", "soul_id": "TestSoul",
             "conversation_id": "integrity:retired"}
    history = [{"role": "user", "content": "Fictional history", "source_conversation_index": 3}]
    conversation_sources.persist_sillytavern_history_snapshot(**scope, history=history, source_message_count=4)
    path, original = conversation_sources._read_sillytavern_snapshot(**scope)
    loads = []
    decode = json.loads
    def counted(text):
        loads.append(True)
        return decode(text)
    monkeypatch.setattr(conversation_sources.json, "loads", counted)
    assert len(conversation_sources.load_sillytavern_tail(**scope, since_cursor=-1, recent_fallback_messages=0)) == 1
    assert len(loads) == 1
    conversation_sources.retire_sillytavern_source(**scope)
    assert decode(path.read_text()) == {**original, "deleted": True}
    assert conversation_sources.load_sillytavern_tail(**scope, since_cursor=-1, recent_fallback_messages=8) == []
    assert conversation_sources.sillytavern_source_deleted(**scope)
    with pytest.raises(ValueError, match="has been deleted"):
        conversation_sources.persist_sillytavern_history_snapshot(**scope, history=[])


@pytest.mark.parametrize("content", [None, "{", '{"deleted":true,"history":[]}'])
def test_sillytavern_unavailable_snapshot_is_not_retirement(tmp_path, content):
    scope = {"storage_dir": tmp_path, "user_id": "TestOwner", "soul_id": "TestSoul",
             "conversation_id": "integrity:unavailable"}
    path = conversation_sources._chat_snapshot_path(**scope, source_label="sillytavern")
    if content is not None:
        path.parent.mkdir(parents=True)
        path.write_text(content)
    assert not conversation_sources.sillytavern_source_deleted(**scope)
    with pytest.raises((FileNotFoundError, ValueError)):
        conversation_sources.load_sillytavern_tail(**scope, since_cursor=-1, recent_fallback_messages=0)


def test_sillytavern_snapshot_write_is_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage_dir = tmp_path / "resources"
    replacements: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def _record_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replacements.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(conversation_sources.os, "replace", _record_replace)

    conversation_sources.persist_sillytavern_history_snapshot(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-a",
        history=[{"role": "user", "name": "Marcos", "content": "hello"}],
        chat_name="Echo",
    )

    assert len(replacements) == 1
    src, dst = replacements[0]
    assert src.parent == dst.parent
    assert src.name.startswith(".latest_history.json.")
    assert dst.name == "latest_history.json"
    assert not src.exists()


def test_load_sillytavern_tail_since_cursor_handles_sparse_indices(tmp_path: Path) -> None:
    storage_dir = tmp_path / "resources"
    conversation_sources.persist_sillytavern_history_snapshot(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-a",
        history=[
            {"role": "user", "name": "TestOwner", "content": "one", "source_conversation_index": 3,
             "source_message_id": "3", "ts_ms": 1000},
            {"role": "assistant", "name": "Echo", "content": "", "source_conversation_index": 5},
            {"role": "user", "name": "OtherPersona", "content": "three", "source_conversation_index": 7,
             "source_message_id": "7", "ts_ms": 2000},
        ],
        chat_name="Echo",
    )

    rows = conversation_sources.load_sillytavern_tail(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-a",
        since_cursor=3,
        recent_fallback_messages=0,
    )
    assert [row["content"] for row in rows] == ["three"]
    assert rows[0]["source_conversation_index"] == 7
    assert rows[0]["source_message_id"] == "7"
    assert rows[0]["speaker"] == "OtherPersona"
    assert rows[0]["received_at"] == "1970-01-01T00:00:02+00:00"


@pytest.mark.parametrize("position", [-1, True, "7", 1.5, None])
def test_sillytavern_snapshot_rejects_invalid_positions(tmp_path: Path, position) -> None:
    scope = dict(storage_dir=tmp_path, user_id="TestOwner", soul_id="TestSoul", conversation_id="chat:fictional")
    conversation_sources.persist_sillytavern_history_snapshot(
        **scope, history=[{"content": "text", "source_conversation_index": position}],
    )
    with pytest.raises(ValueError, match="invalid source position"):
        conversation_sources.load_sillytavern_tail(**scope, since_cursor=-1, recent_fallback_messages=0)


def test_load_sillytavern_tail_raises_when_snapshot_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="sillytavern snapshot missing"):
        conversation_sources.load_sillytavern_tail(
            storage_dir=tmp_path / "resources",
            user_id="u1",
            soul_id="Echo",
            conversation_id="integrity:missing",
            since_cursor=-1,
            recent_fallback_messages=0,
        )


def test_expand_session_ids_propagates_when_parent_session_id_column_missing(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    con = sqlite3.connect(db_path)
    try:
        # sessions table exists but lacks parent_session_id column
        con.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
        con.execute("INSERT INTO sessions (id) VALUES ('s1')")
        con.commit()
    finally:
        con.close()
    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        conversation_sources._expand_session_ids_with_lineage(db_path, ["s1"])


def test_load_whatsapp_web_source_tail_raises_on_initial_read_with_no_matching_rows(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(web_db, messages=[])

    with pytest.raises(FileNotFoundError, match="canonical WhatsApp ID mismatch"):
        conversation_sources.load_whatsapp_web_source_tail(
            conversation_id="whatsapp:dm:99999999999",
            since_cursor=-1,
            recent_fallback_messages=0,
            soul_id="TestSoul",
            web_source_db_path=web_db,
        )


@pytest.mark.parametrize("failure", ["reactions", "author_id", "lock", "corrupt"])
def test_whatsapp_native_broken_history_is_not_unavailable(tmp_path, monkeypatch, failure):
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(web_db, messages=[])
    connect = sqlite3.connect
    con = connect(web_db)
    try:
        if failure == "lock":
            con.execute("BEGIN EXCLUSIVE")
        elif failure == "corrupt":
            con.close()
            web_db.write_bytes(b"Fictional invalid database")
        else:
            con.execute(f"ALTER TABLE whatsapp_messages DROP COLUMN {failure}")
            con.commit()
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, timeout=0))
        with pytest.raises((ValueError, sqlite3.DatabaseError)) as error:
            conversation_sources.load_whatsapp_web_source_tail(
                conversation_id="whatsapp:dm:99999999999", since_cursor=-1,
                recent_fallback_messages=0, soul_id="TestSoul", web_source_db_path=web_db)
        assert not cross_history._whatsapp_source_unavailable("whatsapp:dm:99999999999", error.value)
    finally:
        con.close()


def test_load_whatsapp_web_source_tail_no_error_on_initial_read_with_messages_filtered_by_timestamp(
    tmp_path: Path,
) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {"msg_key": "old", "timestamp": 50, "body": "before cutoff"},
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
        min_timestamp=100.0,
    )
    assert rows == []


def test_load_whatsapp_web_source_tail_after_rowid_no_error_when_no_new_rows(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {"msg_key": "one", "timestamp": 100, "body": "already seen"},
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail_after_rowid(
        conversation_id="whatsapp:dm:15133278228",
        after_rowid=999,
        soul_id="Siri",
        web_source_db_path=web_db,
    )
    assert rows == []


def test_web_source_reaction_rendered_into_content(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "m1",
                "timestamp": 100,
                "body": "hello",
                "reactions": '{"15133278228": "❤️"}',
            }
        ],
        contacts=[
            {
                "contact_id": "15133278228@c.us",
                "contact_local_id": "15133278228",
                "name": "Marcos",
            }
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
    )
    assert len(rows) == 1
    assert rows[0]["content"] == "hello [reacted ❤️ — Marcos]"
    assert "role" not in rows[0]


def test_web_source_multiple_reactors(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    _write_web_source_db(
        web_db,
        messages=[
            {
                "msg_key": "m1",
                "timestamp": 100,
                "body": "hey",
                "reactions": '{"aaa": "❤️", "bbb": "😂"}',
            }
        ],
        contacts=[
            {"contact_id": "aaa@c.us", "contact_local_id": "aaa", "name": "Alice"},
            {"contact_id": "bbb@c.us", "contact_local_id": "bbb", "name": "Bob"},
        ],
    )

    rows = conversation_sources.load_whatsapp_web_source_tail(
        conversation_id="whatsapp:dm:15133278228",
        since_cursor=-1,
        recent_fallback_messages=0,
        soul_id="Siri",
        web_source_db_path=web_db,
    )
    assert len(rows) == 1
    content = rows[0]["content"]
    assert content.startswith("hey [reacted ")
    assert "❤️ — Alice" in content
    assert "😂 — Bob" in content


def test_web_source_outdated_schema_raises(tmp_path: Path) -> None:
    web_db = tmp_path / "web_source.db"
    # Create DB without the reactions column (old schema)
    con = sqlite3.connect(str(web_db))
    try:
        con.executescript(
            """
            CREATE TABLE whatsapp_messages (
              msg_key TEXT PRIMARY KEY,
              chat_id TEXT NOT NULL,
              chat_local_id TEXT NOT NULL,
              from_me INTEGER NOT NULL,
              timestamp INTEGER NOT NULL,
              type TEXT NOT NULL,
              body TEXT,
              author_id TEXT,
              author_local_id TEXT,
              from_id TEXT,
              from_local_id TEXT,
              to_id TEXT,
              to_local_id TEXT,
              has_media INTEGER NOT NULL DEFAULT 0,
              media_placeholder TEXT,
              ack INTEGER,
              revoked INTEGER NOT NULL DEFAULT 0,
              revoke_source TEXT,
              source TEXT NOT NULL,
              first_seen_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL,
              raw_json TEXT NOT NULL
            );
            CREATE TABLE whatsapp_contacts (
              contact_id TEXT PRIMARY KEY,
              contact_local_id TEXT NOT NULL,
              name TEXT,
              short_name TEXT,
              push_name TEXT,
              verified_name TEXT,
              is_me INTEGER NOT NULL DEFAULT 0,
              is_user INTEGER NOT NULL DEFAULT 0,
              is_group INTEGER NOT NULL DEFAULT 0,
              raw_json TEXT,
              updated_at INTEGER NOT NULL
            );
            INSERT INTO whatsapp_messages (
              msg_key, chat_id, chat_local_id, from_me, timestamp, type, source,
              first_seen_at, updated_at, raw_json
            ) VALUES ('k1', '15550000001@c.us', '15550000001', 0, 100, 'chat', 'test', 100, 100, '{}');
            """
        )
        con.commit()
    finally:
        con.close()

    with pytest.raises(ValueError, match="reactions column missing"):
        conversation_sources.load_whatsapp_web_source_tail(
            conversation_id="whatsapp:dm:15550000001",
            since_cursor=-1,
            recent_fallback_messages=0,
            soul_id="TestSoul",
            web_source_db_path=web_db,
        )
