"""Basic tests for the application."""

import asyncio
import json
import logging
import os
import sqlite3
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from app import main
from tests import AnchorService, SavedBatchService
from app.services import consolidation, conversation_sources, crud_endpoints, retrieve_orchestration, segment, service_factory, soul_summaries, souls
from memu.app.dossier import DossierRevisionStaleError
from memu.app.graph import DossierMembershipConflictError, EntityActionConflictError, EntityMergeConflictError
from memu.app.memorize_segments import grouped_chat_happened_at


def _route_endpoint(name: str):
    return next(route.endpoint for route in main.app.routes if route.name == name)


def test_browser_mutations_block_before_config_write(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"listen": {"host": "127.0.0.1"}}))
    writes = []
    monkeypatch.setattr(main, "_config_path", lambda: path)
    monkeypatch.setattr(main, "_save_config", writes.append)
    monkeypatch.setattr(main, "_refresh_runtime_limits", lambda: None)
    monkeypatch.setattr(main, "_ensure_storage_paths", lambda _cfg: None)
    monkeypatch.setattr(main, "_clear_cached_services", lambda: None)
    monkeypatch.setattr(main, "_CONFIG", {"listen": {"host": "127.0.0.1"}})
    client = TestClient(main.app, base_url="http://127.0.0.1:8099")
    for headers in (
        {"origin": "https://foreign.example", "sec-fetch-site": "same-origin"},
        {"origin": "null"}, {"origin": ""}, {"sec-fetch-site": "cross-site"},
        {"sec-fetch-site": "same-site"}, {"sec-fetch-site": ""},
        {"host": "foreign.example", "origin": "http://foreign.example"},
    ):
        response = client.post("/config", content='{"test_marker":true}', headers=headers)
        assert response.status_code == 403
    assert writes == []
    assert client.post("/config", content='{"test_marker":true}').status_code == 200
    assert writes[0]["test_marker"] is True
    assert main._ACTIVE_HTTP_REQUESTS == main._ACTIVE_WORK_REQUESTS == 0
    assert main._LAST_HTTP[-2]["status"] == 403 and main._LAST_HTTP[-1]["status"] == 200


def test_browser_mutation_guard_preserves_native_and_mentra_requests(monkeypatch):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    monkeypatch.setitem(main._CONFIG, "listen", {"host": "127.0.0.1"})
    app = FastAPI()
    app.middleware("http")(main._trace_requests)
    calls = []
    async def probe(request: Request):
        calls.append((request.method, request.url.path))
        return {"ok": True}
    for path in ("/probe", "/integration/mentra/probe", "/integration/mentra-impostor/probe"):
        app.add_api_route(path, probe, methods=["GET", "POST", "PATCH", "DELETE"])
    client = TestClient(app, base_url="http://127.0.0.1:8099")
    for method in ("POST", "PATCH", "DELETE"):
        assert client.request(method, "/probe", headers={"origin": "null"}).status_code == 403
        assert client.request(method, "/probe").status_code == 200
        assert client.request(method, "/probe", headers={"host": "native.example"}).status_code == 200
        assert client.request(method, "/probe", headers={"origin": "http://127.0.0.1:8099", "sec-fetch-site": "same-origin"}).status_code == 200
        assert client.request(method, "/probe", headers={"sec-fetch-site": "none"}).status_code == 200
    assert len(calls) == 12
    assert client.get("/probe", headers={"origin": "null"}).status_code == 200
    assert client.post("/integration/mentra/probe", headers={"origin": "null", "sec-fetch-site": "cross-site"}).status_code == 200
    assert client.post("/integration/mentra-impostor/probe", headers={"origin": "null"}).status_code == 403
    monkeypatch.setitem(main._CONFIG, "listen", {"host": "LAN.Example"})
    configured = TestClient(app, base_url="http://lan.example:8099")
    assert configured.post("/probe", headers={"origin": "http://lan.example:8099"}).status_code == 200
    for host in ("0.0.0.0", "::"):
        monkeypatch.setitem(main._CONFIG, "listen", {"host": host})
        assert configured.post("/probe", headers={"origin": "https://foreign.example"}).status_code == 403
        assert configured.post("/probe", headers={"origin": "http://lan.example:8099"}).status_code == 200
    for listen in (None, "invalid", {"host": 1}):
        monkeypatch.setitem(main._CONFIG, "listen", listen)
        assert client.post("/probe", headers={"origin": "http://127.0.0.1:8099"}).status_code == 200
        assert configured.post("/probe", headers={"origin": "http://lan.example:8099"}).status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["masked_key", "encoding", "disk", "non_object"])
async def test_config_save_failures_are_logged_without_overwriting_or_dumping_keys(
    tmp_path, monkeypatch, caplog, failure,
):
    path = tmp_path / "config.json"
    current = {"llm": {"api_key": "fictional-server-key"},
               "mentra": {"gemini_api_key": "fictional-voice-key"}}
    original = b"\xff" if failure == "encoding" else json.dumps(current).encode()
    path.write_bytes(original)
    monkeypatch.setattr(main, "_config_path", lambda: path)
    monkeypatch.setattr(main, "_CONFIG", current)
    writes = []
    def save(config):
        if failure == "disk":
            raise PermissionError("fictional config directory is read-only")
        writes.append(config)
    monkeypatch.setattr(main, "_save_config", save)
    def forbidden(*_args):
        pytest.fail("Failed save must not reload configuration or close services")
    for name in ("_refresh_runtime_limits", "_ensure_storage_paths", "_clear_cached_services"):
        monkeypatch.setattr(main, name, forbidden)
    async def body():
        if failure == "non_object":
            return []
        return {"mentra": {"gemini_api_key": "***" if failure == "masked_key" else "fictional-new-voice-key"}}
    with caplog.at_level(logging.WARNING, logger=main.logger.name):
        with pytest.raises(HTTPException) as raised:
            await main.set_config(SimpleNamespace(json=body))
    assert raised.value.status_code == 400
    assert path.read_bytes() == original and main._CONFIG is current and not writes
    records = [record for record in caplog.records if record.name == main.logger.name]
    assert len(records) == 1
    if failure == "non_object":
        assert records[0].getMessage() == "config.set refused (HTTP 400)"
        assert raised.value.detail == "Config must be a JSON object"
    else:
        assert records[0].getMessage() == "config.set failed" and records[0].exc_info
        assert raised.value.detail == "Internal Server Error. Check server logs."
    for key in ("fictional-server-key", "fictional-voice-key", "fictional-new-voice-key"):
        assert key not in caplog.text and key not in raised.value.detail


@pytest.mark.asyncio
async def test_model_mapping_config_patch_preserves_file_settings(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    initial = {"claude_code": False, "llm": {
        "api_key": "fictional-base-key", "chat_model": "base-model",
        "embedding": {"api_key": "fictional-embedding-key"},
        "step_models": {"memory_extract": "extract-model"},
    }, "untouched": "file-edit"}
    path.write_text(json.dumps(initial))
    monkeypatch.setattr(main, "_config_path", lambda: path)
    monkeypatch.setattr(main, "_save_config", lambda cfg: path.write_text(json.dumps(cfg)))
    monkeypatch.setattr(main, "_refresh_runtime_limits", lambda: None)
    monkeypatch.setattr(main, "_ensure_storage_paths", lambda cfg: None)
    monkeypatch.setattr(main, "_clear_cached_services", lambda: None)

    async def body():
        return {"claude_code": True, "llm": {
            "step_models": {"reflection": "reflection-model"},
        }}

    response = await main.set_config(SimpleNamespace(json=body))
    saved = json.loads(path.read_text())
    assert saved["llm"]["api_key"] == "fictional-base-key"
    assert saved["llm"]["embedding"] == initial["llm"]["embedding"]
    assert saved["llm"]["step_models"] == {"memory_extract": "extract-model", "reflection": "reflection-model"}
    assert saved["untouched"] == "file-edit" and saved["claude_code"] is True
    assert "fictional-base-key" not in response.body.decode()
    assert "fictional-embedding-key" not in response.body.decode()


@pytest.mark.asyncio
async def test_graph_service_lookup_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = _route_endpoint("memory_graph")
    for marker in ("first", "second"):
        svc = SimpleNamespace(graph_recent=lambda **kwargs: marker)
        monkeypatch.setattr(main, "_get_service_from_payload", lambda payload, **_kwargs: svc)
        assert await endpoint(user_id="TestOwner", soul_id="TestSoul") == marker


@pytest.mark.asyncio
async def test_entity_service_lookup_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = _route_endpoint("atomic_memory_entities")
    for marker in ("first", "second"):
        svc = SimpleNamespace(graph_atomic_entities=lambda **kwargs: marker)
        monkeypatch.setattr(main, "_get_service_from_payload", lambda payload, **_kwargs: svc)
        assert await endpoint(user_id="TestOwner", soul_id="TestSoul") == marker


def _messages_table_exists(con: sqlite3.Connection) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'messages'"
    ).fetchone()
    return row is not None


@pytest.mark.asyncio
async def test_review_routes_registered_and_lookups_are_live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    expected = {
        "memory_graph_item": ("/memory/{item_id}", "GET"),
        "memory_graph_pending": ("/pending", "GET"),
        "soul_summary_update": ("/soul-summary/{kind}", "PATCH"),
        "soul_summary_approve": ("/soul-summary/{kind}/approve", "POST"),
        "memory_graph_item_update": ("/memory/{item_id}", "PATCH"),
        "memory_graph_item_approve": ("/memory/{item_id}/approve", "POST"),
        "memory_graph_item_delete": ("/memory/{item_id}", "DELETE"),
        "memory_graph_category_update": ("/category/{category_id}", "PATCH"),
        "memory_graph_category_memory_attach": ("/category/{category_id}/memory/{memory_id}", "PUT"),
        "memory_graph_category_memory_detach": ("/category/{category_id}/memory/{memory_id}", "DELETE"),
        "memory_graph_category_approve": ("/category/{category_id}/approve", "POST"),
    }
    for name, (path, method) in expected.items():
        routes = [route for route in main.app.routes if route.name == name]
        assert len(routes) == 1
        route = routes[0]
        assert (route.path, route.methods, route.operation_id, route.tags) == (path, {method}, name, [])

    endpoint = _route_endpoint("memory_graph_pending")
    guarded_connect = main._sqlite_connect
    for revision in (1, 2):
        path = tmp_path / f"review-{revision}.db"
        con = guarded_connect(path)
        main._soul_state.ensure_schema(con)
        con.execute("UPDATE soul_state SET summaries_revision = ? WHERE id = 1", (revision,))
        con.commit()
        con.close()
        connected = []

        def connect(db_path):
            connected.append(db_path)
            return guarded_connect(db_path)

        svc = SimpleNamespace(graph_list_pending=lambda **kwargs: {"marker": revision})
        monkeypatch.setattr(main, "_get_service_from_payload", lambda payload, **_kwargs: svc)
        monkeypatch.setattr(main, "_sqlite_current_path", lambda uid, sid: path)
        monkeypatch.setattr(main, "_sqlite_connect", connect)
        out = await endpoint(user_id="TestOwner", soul_id="TestSoul")
        assert (out["marker"], out["summaries_revision"], connected) == (revision, revision, [path])


def _review_test_service(tmp_path: Path, monkeypatch, scope):
    from memu.app import category_summary_journal

    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path / "journals")
    path = tmp_path / "soul.db"
    service = main.MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": f"sqlite:///{path}"}},
        user_config={"model": main.STUserModel},
    )
    store = service.database
    with store._sessions.session() as session:
        session.add(store._sqla_models.MemoryCategory(id="c1", name="Review", description="", summary="shown", kind="topic", **scope))
        for index in (1, 2):
            session.add(store._sqla_models.MemoryItem(id=f"m{index}", memory_type="knowledge", summary=f"Example {index}", memory_ref=index, **scope))
        session.commit()
    store.memory_category_repo.update_category(category_id="c1", embedding=[1.0, 0.0])
    con = main._sqlite_connect(path)
    main._soul_state.ensure_schema(con)
    con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _uid, _sid: path)
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["embedding", "write", "approval"])
async def test_category_review_failure_rolls_back_prose_revision_and_cache(monkeypatch, tmp_path, failure):
    from memu.app import graph

    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    store = service.database
    before = store.memory_category_repo.list_categories(scope)["c1"]
    journals = []
    monkeypatch.setattr(graph, "append_category_summary_journal", lambda **entry: journals.append(entry))
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)

    class Embedder:
        async def embed(self, _texts):
            raise RuntimeError("embedding failed")

    if failure == "embedding":
        monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: Embedder())
    elif failure == "write":
        original = service.write_graph_category_update

        def fail_write(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("write failed")

        monkeypatch.setattr(service, "write_graph_category_update", fail_write)
    else:
        def fail_approval(*args, **kwargs):
            raise RuntimeError("approval failed")

        monkeypatch.setattr(store.memory_category_repo, "approve_category_summary", fail_approval)

    payload = {"summary": "## Section\nEdited", "approved": True, "displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0}
    if failure == "embedding":
        payload["title"] = "Changed title"
    with pytest.raises(RuntimeError, match="failed"):
        await _route_endpoint("memory_graph_category_update")("c1", "TestOwner", "TestSoul", payload)
    assert store.memory_category_repo.list_categories(scope)["c1"] == before
    assert journals == []
    with store._sessions.session() as session:
        assert session.connection().connection.driver_connection.row_factory is None
    con = main._sqlite_connect(tmp_path / "soul.db")
    try:
        assert con.execute("SELECT summary, approved_summary FROM categories WHERE id = 'c1'").fetchone() == ("shown", None)
        assert con.execute("SELECT summaries_revision FROM soul_state").fetchone()[0] == 0
    finally:
        con.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("competing", ["summary", "name", "filing"])
async def test_category_review_rejects_edit_during_embedding(monkeypatch, tmp_path, competing):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    store = service.database
    entered, release = asyncio.Event(), asyncio.Event()

    class Embedder:
        async def embed(self, _texts):
            entered.set()
            await release.wait()
            return [[0.0, 1.0]]

    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: Embedder())
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)
    payload = {"summary": "## Section\nEdited", "title": "Requested title"}
    if competing == "filing":
        node = service.graph_memory("category:c1", where=scope)
        payload["dossier_version"] = f"{node['id']}@{node['updated_at']}"
    else:
        payload.update(displayed_summary="shown", displayed_title="Review", displayed_description="", summaries_revision=0)
    task = asyncio.create_task(_route_endpoint("memory_graph_category_update")("c1", "TestOwner", "TestSoul", payload))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if competing == "filing":
            await _route_endpoint("memory_graph_category_memory_attach")(
                "c1", "m1", **scope, payload={"dossier_version": payload["dossier_version"]},
            )
        else:
            store.memory_category_repo.update_category(category_id="c1", **{competing: "Concurrent edit"})
        release.set()
        with pytest.raises(HTTPException) as error:
            await task
        assert error.value.status_code == 409
        saved = store.memory_category_repo.list_categories(scope)["c1"]
        if competing == "filing":
            assert saved.summary == "shown" and saved.name == "Review"
        else:
            assert error.value.detail == "summary_snapshot_stale"
            assert getattr(saved, competing) == "Concurrent edit"
        assert saved.approved_summary is None
        con = main._sqlite_connect(tmp_path / "soul.db")
        try:
            assert con.execute("SELECT summaries_revision FROM soul_state").fetchone()[0] == int(competing == "filing")
        finally:
            con.close()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["name", "description"])
@pytest.mark.parametrize("action", ["update", "approve", "memory_attach", "memory_detach"])
async def test_category_review_rejects_unseen_identity(monkeypatch, tmp_path, field, action):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    store = service.database
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)
    store.memory_category_repo.update_category(category_id="c1", **{field: "Unseen text"})
    payload = {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0}
    if action == "update":
        payload.update(summary="## Section\nEdited", approved=True)
    args = ("c1", "m1", "TestOwner", "TestSoul") if action.startswith("memory_") else ("c1", "TestOwner", "TestSoul")
    endpoint = _route_endpoint(f"memory_graph_category_{action}")
    with pytest.raises(HTTPException) as stale:
        await endpoint(*args, payload)
    assert (stale.value.status_code, stale.value.detail) == (409, "summary_snapshot_stale")
    saved = store.memory_category_repo.list_categories(scope)["c1"]
    assert saved.summary == "shown" and saved.approved_summary is None
    assert getattr(saved, field) == "Unseen text"
    assert store.category_item_repo.list_relations(scope) == []
    assert not (tmp_path / "journals").exists()
    con = main._sqlite_connect(tmp_path / "soul.db")
    assert con.execute("SELECT summaries_revision FROM soul_state").fetchone()[0] == 0
    con.close()
    payload.update(displayed_title=f" {saved.name} ", displayed_description=f" {saved.description or ''} ", displayed_summary=" shown ")
    result = await endpoint(*args, payload)
    assert result["summaries_revision"] == 1


@pytest.mark.asyncio
async def test_chat_dossier_receipt_chains_across_filing_but_not_records(monkeypatch, tmp_path):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    store = service.database
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: service)
    with store._sessions.session() as session:
        session.add(store._sqla_models.MemoryCategory(id="c2", name="Other", description="", summary="Notes", kind="topic", **scope))
        session.commit()

    def receipt(node):
        return f"{node['id']}@{node['updated_at']}"

    a, b = [service.graph_memory(f"category:{cid}", where=scope) for cid in ("c1", "c2")]
    edit = _route_endpoint("memory_graph_category_update")
    attach = _route_endpoint("memory_graph_category_memory_attach")
    a = await edit(a["id"], **scope, payload={"summary": "First edit", "dossier_version": receipt(a)})
    filed = await attach(b["id"], "m1", **scope, payload={"dossier_version": receipt(b)})
    assert filed["summaries_revision"] == 2 and receipt(filed) != receipt(b)
    class InterleavedEmbedder:
        async def embed(self, _texts):
            # Commit a human edit to A after B's receipt check but before B's transaction.
            updated = await edit(a["id"], **scope, payload={
                "summary": "Owner edited A", "summaries_revision": filed["summaries_revision"],
                "displayed_title": a["label"], "displayed_description": a["description"],
                "displayed_summary": a["summary"],
            })
            assert updated["summaries_revision"] == 3
            return [[0.0, 1.0]]

    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: InterleavedEmbedder())
    saved = await edit(b["id"], **scope, payload={
        "summary": "Following filing", "title": "New title", "dossier_version": receipt(filed),
    })
    assert saved["summaries_revision"] == 4 and saved["summary"] == "## unlabeled\nFollowing filing"
    assert service.graph_memory(a["id"], where=scope)["summary"] == "## unlabeled\nOwner edited A"
    owner = await edit(b["id"], **scope, payload={
        "summary": "Owner correction [M1]", "summaries_revision": saved["summaries_revision"],
        "displayed_title": saved["label"], "displayed_description": saved["description"] or "",
        "displayed_summary": saved["summary"],
    })
    for wrong in (receipt(saved), f"{a['id']}@{owner['updated_at']}"):
        with pytest.raises(HTTPException) as stale:
            await edit(b["id"], **scope, payload={"summary": "Stale overwrite", "dossier_version": wrong})
        assert stale.value.status_code == 409
    assert service.graph_memory(b["id"], where=scope)["summary"] == owner["summary"]
    detach = _route_endpoint("memory_graph_category_memory_detach")
    for version, reason in ((receipt(saved), "changed"), (receipt(owner), "[M1]")):
        with pytest.raises(HTTPException) as blocked:
            await detach(b["id"], "m1", **scope, payload={"dossier_version": version})
        assert blocked.value.status_code == 409
        assert reason in blocked.value.detail
    uncited = await edit(b["id"], **scope, payload={"summary": "No citation", "dossier_version": receipt(owner)})
    detached = await detach(b["id"], "m1", **scope, payload={"dossier_version": receipt(uncited)})
    assert receipt(detached) != receipt(uncited) and not detached["members"]


def test_category_membership_caller_noop_does_not_commit(monkeypatch, tmp_path):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    store = service.database
    store.category_item_repo.link_item_category("m1", "c1", scope)
    with store._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        store.memory_category_repo.update_category(category_id="c1", description="Uncommitted", session=session)
        service.graph_set_category_membership("c1", "m1", attached=True, expected_displayed_summary="shown", where=scope, session=session)
        session.rollback()
    assert store.memory_category_repo.list_categories(scope)["c1"].description == ""


def _background_whatsapp_policy(chat_id: str) -> None:
    home = Path(main._CONFIG["hermes"]["home"])
    (home / "memu.json").write_text(json.dumps({
        "whatsapp": {"channels": {chat_id: {"policy": "full", "memorize": False}}},
    }), encoding="utf-8")


def _retrieve_state_row() -> dict[str, Any]:
    return {
        "memorize_chat": True,
        "digest_cursor": 0,
        "last_memorize_at": None,
        "prior_context": "",
        "memory_cache": [],
        "intentions_active": [],
    }


def test_turn_state_write_consumes_prior_context_after_successful_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {
                "prior_context": "APImw memory line",
                "apimw_subconscious_insight": "old whisper",
                "memory_cache": [],
                "intentions_active": [],
            },
            None,
            None,
        ),
    )

    def _write_state(*_args: Any, **kwargs: Any) -> tuple[dict[str, Any], None]:
        captured.update(kwargs["updates"])
        return dict(captured), None

    monkeypatch.setattr(main, "_write_conversation_state", _write_state)

    svc = SimpleNamespace(graph_delete_memories=lambda *_a, **_k: None)
    state, _, memory_ids = main._turn_state_write(
        "conv",
        "user",
        "soul",
        "",
        [],
        [],
        svc=svc,
        scope={"user_id": "user", "soul_id": "soul"},
        prepared_annulments=[],
    )

    assert captured["prior_context"] is None
    assert captured["apimw_subconscious_insight"] is None
    assert captured["undo_snapshot"]["annulment_memory_ids"] == []
    first_id = captured["undo_snapshot"]["turn_id"]
    assert main.uuid.UUID(first_id).version == 4
    assert state["prior_context"] is None
    assert memory_ids == []
    main._turn_state_write(
        "conv", "user", "soul", "", [], [], svc=svc,
        scope={"user_id": "user", "soul_id": "soul"}, prepared_annulments=[],
    )
    assert captured["undo_snapshot"]["turn_id"] != first_id


def test_scheduled_turn_preserves_the_existing_undo_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({"memory_cache": [], "intentions_active": []}, None, None),
    )
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda *_a, **kwargs: (captured.update(kwargs["updates"]) or kwargs["updates"], None),
    )
    token = main._TURN_PRESERVE_UNDO.set(True)
    try:
        main._turn_state_write(
            "conv", "user", "soul", "", [], [],
            svc=SimpleNamespace(graph_delete_memories=lambda *_a, **_k: None),
            scope={"user_id": "user", "soul_id": "soul"},
            prepared_annulments=[],
        )
    finally:
        main._TURN_PRESERVE_UNDO.reset(token)

    assert "undo_snapshot" not in captured


def test_persist_actual_annulments_uses_ids_removed_from_latest_state() -> None:
    created: list[str] = []

    class _Repo:
        def create_item(self, **kwargs: Any) -> SimpleNamespace:
            created.append(str(kwargs["summary"]))
            return SimpleNamespace(id=f"memory-{len(created)}")

    svc = SimpleNamespace(database=SimpleNamespace(memory_item_repo=_Repo()))
    next_intentions, removed, memory_ids = main._persist_actual_annulments(
        svc=svc,
        session=None,
        scope={"user_id": "Fictional User", "soul_id": "Fictional Soul"},
        conversation_id="chat:fictional",
        current_intentions=[
            {"id": "still-here", "text": "Still here"},
            {"id": "reworded", "text": "Current wording"},
        ],
        annulment_ids=["still-here", "reworded", "already-gone"],
        prepared=[
            {
                "intention_id": "still-here",
                "summary": "Completed the current intention.",
                "embedding": [1.0],
                "happened_at": datetime.now(UTC),
            },
            {
                "intention_id": "already-gone",
                "summary": "This stale event must not be written.",
                "embedding": [1.0],
                "happened_at": datetime.now(UTC),
            },
            {
                "intention_id": "reworded",
                "summary": "Completed the reworded intention.",
                "embedding": [1.0],
                "happened_at": datetime.now(UTC),
            },
        ],
    )

    assert next_intentions == []
    assert removed == [
        {"item": {"id": "still-here", "text": "Still here"}, "position": 0},
        {"item": {"id": "reworded", "text": "Current wording"}, "position": 1},
    ]
    assert memory_ids == ["memory-1", "memory-2"]
    assert created == ["Completed the current intention.", "Completed the reworded intention."]
    with pytest.raises(ValueError, match="no prepared completion memory"):
        main._persist_actual_annulments(svc=svc, session=None,
            scope={"user_id": "Fictional User", "soul_id": "Fictional Soul"},
            conversation_id="chat:fictional", current_intentions=[{"id": "new", "text": "New intention"}],
            annulment_ids=["new"], prepared=[])
    assert len(created) == 2


@pytest.mark.asyncio
async def test_annulment_memories_are_dated_historical_events(monkeypatch) -> None:
    created: list[dict[str, Any]] = []

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 13, 2, 30, tzinfo=UTC).astimezone(tz)

        def astimezone(self, tz=None):
            return super().astimezone(tz if tz is not None else timezone(timedelta(hours=-5)))

    monkeypatch.setattr(main, "datetime", _Clock)

    class _Repo:
        def create_item(self, **kwargs: Any) -> SimpleNamespace:
            created.append(kwargs)
            return SimpleNamespace(id=f"memory-{len(created)}")

    svc = SimpleNamespace(
        embed=lambda *_a, **_k: None,
        database=SimpleNamespace(memory_item_repo=_Repo()),
    )

    async def _embed(texts: list[str], **_kwargs: Any) -> list[list[float]]:
        return [[1.0] for _ in texts]

    svc.embed = _embed
    prepared = await main._prepare_annulment_memories(
        svc=svc,
        intentions_before=[
            {"id": "a", "text": "Ask about sleep"},
            {"id": "b", "text": "Check the weather"},
        ],
        annulments=[
            {"intention_id": "a", "status": "completed", "note": ""},
            {"intention_id": "b", "status": "deleted", "note": "No longer needed"},
        ],
    )
    ids = main._persist_annulment_memories(
        svc=svc,
        session=None,
        scope={"user_id": "Fictional User", "soul_id": "Fictional Soul"},
        conversation_id="chat",
        prepared=prepared,
    )

    event_at = created[0]["happened_at"]
    assert event_at == datetime(2026, 10, 13, 2, 30, tzinfo=UTC)
    assert event_at.tzinfo is UTC
    assert ids == ["memory-1", "memory-2"]
    assert [row["happened_at"] for row in created] == [event_at, event_at]
    assert created[0]["summary"] == 'On 2026-10-12, I marked "Ask about sleep" as completed.'
    assert created[1]["summary"] == (
        'On 2026-10-12, I marked "Check the weather" as deleted. Note: No longer needed'
    )

    async def _short_embed(_texts: list[str], **_kwargs: Any) -> list[list[float]]:
        return [[1.0]]

    svc.embed = _short_embed
    with pytest.raises(ValueError, match="embedding count"):
        await main._prepare_annulment_memories(
            svc=svc,
            intentions_before=[
                {"id": "a", "text": "Ask about sleep"},
                {"id": "b", "text": "Check the weather"},
            ],
            annulments=[
                {"intention_id": "a", "status": "completed", "note": ""},
                {"intention_id": "b", "status": "deleted", "note": ""},
            ],
        )
    assert len(created) == 2


@pytest.mark.asyncio
async def test_turn_undo_restores_state_before_best_effort_reflection_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    operations: list[str] = []
    deleted: list[tuple[list[str], dict[str, str]]] = []
    writes: list[dict[str, Any]] = []
    snapshot = {
        "turn_id": "fictional-matching-turn",
        "memory_cache_entry": "turn",
        "annulled_intentions": [
            {"item": {"id": "a", "text": "Ask about sleep"}, "position": 0}
        ],
        "annulment_memory_ids": ["memory-1", "memory-2"],
    }

    def _delete_memory(item_id, *, where):
        operations.append("delete")
        deleted.append(([item_id], where))
        return {"memory_id": item_id}

    svc = SimpleNamespace(graph_delete_memory=_delete_memory)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: svc)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {
                "undo_snapshot": snapshot,
                "memory_cache": ["before", "turn", "later"],
                "intentions_active": [{"id": "newer", "text": "Newer intention"}],
            },
            None,
            tmp_path / "TestSoul.db",
        ),
    )
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda *_a, **kwargs: (operations.append("restore") or writes.append(kwargs["updates"]) or ({}, None)),
    )

    out = await main.conversation_turn_undo(
        "chat",
        {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
    )

    assert out == {"status": "restored"}
    assert operations == ["restore", "delete", "delete"]
    assert deleted == [
        (["memory-1"], {"user_id": "Fictional User", "soul_id": "Fictional Soul"}),
        (["memory-2"], {"user_id": "Fictional User", "soul_id": "Fictional Soul"}),
    ]
    assert writes == [{
        "memory_cache": ["before", "later"],
        "intentions_active": [
            {"id": "a", "text": "Ask about sleep"},
            {"id": "newer", "text": "Newer intention"},
        ],
        "undo_snapshot": None,
    }]

    writes.clear()
    deleted.clear()

    def _delete_uncited(item_id, *, where):
        if item_id == "memory-1":
            raise main.MemoryCitationConflictError([{"id": "category:fictional"}])
        deleted.append(([item_id], where))
        return {"memory_id": item_id}
    svc.graph_delete_memory = _delete_uncited
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        out = await main.conversation_turn_undo(
            "chat",
            {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
        )
    assert deleted == [
        (["memory-2"], {"user_id": "Fictional User", "soul_id": "Fictional Soul"}),
    ]
    assert "memory-1" in out["cleanup_warning"]
    assert "cited annulment reflection retained" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)

    writes.clear()
    operations.clear()
    caplog.clear()
    svc.graph_delete_memory = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("delete failed"))
    with caplog.at_level(logging.ERROR):
        out = await main.conversation_turn_undo(
            "chat",
            {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
        )
    assert out["status"] == "restored"
    assert "delete failed" in out["cleanup_warning"]
    assert "memory-1" in out["cleanup_warning"]
    assert len(writes) == 1
    assert "memory-1" in caplog.text

    writes.clear()
    svc.graph_delete_memory = lambda *_a, **_k: (_ for _ in ()).throw(KeyError("missing group member"))
    out = await main.conversation_turn_undo(
        "chat",
        {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
    )
    assert out["status"] == "restored"
    assert "missing group member" in out["cleanup_warning"]
    assert len(writes) == 1

    writes.clear()
    caplog.clear()
    monkeypatch.setattr(
        main, "_get_service_from_payload",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cleanup unavailable")),
    )
    with caplog.at_level(logging.ERROR):
        out = await main.conversation_turn_undo(
            "chat",
            {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
        )
    assert out["status"] == "restored" and len(writes) == 1
    assert "memory-1" in out["cleanup_warning"] and "memory-2" in out["cleanup_warning"]
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "memory-1" in messages and "memory-2" in messages

    snapshot.pop("annulment_memory_ids")
    monkeypatch.setattr(
        main,
        "_get_service_from_payload",
        lambda _payload, **_kwargs: (_ for _ in ()).throw(AssertionError("legacy undo needs no service")),
    )
    assert await main.conversation_turn_undo(
        "chat",
        {"user": {"user_id": "Fictional User", "soul_id": "Fictional Soul"}, "turn_id": snapshot["turn_id"]},
    ) == {"status": "restored"}


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_id,stored_id", [
    (None, "current-turn"), ("", "current-turn"), ("old-turn", "current-turn"),
    (123, "current-turn"), (["current-turn"], "current-turn"),
    (" current-turn ", "current-turn"), ("old-turn", None),
])
async def test_turn_undo_requires_exact_snapshot_identity_before_any_cleanup(monkeypatch, requested_id, stored_id):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "sillytavern:qualified-undo"
    snapshot = {"memory_cache": ["before"], "memory_cache_entry": "latest",
                "annulled_intentions": [], "annulment_memory_ids": ["must-not-clean-up"]}
    if stored_id is not None:
        snapshot["turn_id"] = stored_id
    main._write_conversation_state(cid, **scope, updates={
        "memory_cache": ["before", "latest"], "intentions_active": [], "undo_snapshot": snapshot,
    })
    before = main._load_turn_state_and_soul_card(cid, **scope)[0]
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: pytest.fail("stale Undo loaded cleanup service"))
    payload = {"user": scope}
    if requested_id is not None:
        payload["turn_id"] = requested_id
    assert await main.conversation_turn_undo(cid, payload) == {"status": "snapshot_mismatch"}
    assert main._load_turn_state_and_soul_card(cid, **scope)[0] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ordinary", "dry_run", "preserved"])
async def test_native_turn_metadata_matches_published_snapshot_without_tagging_preserved_work(monkeypatch, mode):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "sillytavern:turn-identity"
    old = {"turn_id": "existing-foreground", "memory_cache": [], "memory_cache_entry": None,
           "annulled_intentions": [], "annulment_memory_ids": []}
    main._write_conversation_state(cid, **scope, updates={"undo_snapshot": old})

    class Service(AnchorService):
        async def chat(self, *_args, **_kwargs):
            return json.dumps({"working_thought": "A fictional private thought.", "annulments": [],
                               "rehearsal": "A fictional reply.", "response_target": "respond",
                               "response": "A fictional reply."})

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: Service())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_kw: {})
    monkeypatch.setattr(main, "_prepare_auto_memorize", lambda *_a, **_kw: (0, None))
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_kw: None)
    monkeypatch.setitem(main._CONFIG, "retrieve", {"apimw_enabled": False})
    payload = {"user": scope, "message": "A fictional question.", "chat_name": "Personal",
               "dry_run": mode == "dry_run", "trace_id": "reusable-trace",
               "prompt_override_payload": {"user_prompt": "A fictional question.", "system_prompt": "Fictional system.",
                                           "memory_cache": [], "retrieve_rag": {"items": [], "categories": [], "resources": []}}}
    if mode != "ordinary":
        monkeypatch.setattr(main.uuid, "uuid4", lambda: pytest.fail("dry/preserved turn minted a reply identity"))
    token = main._TURN_PRESERVE_UNDO.set(mode == "preserved")
    try:
        response = await main.conversation_turn(cid, payload)
    finally:
        main._TURN_PRESERVE_UNDO.reset(token)
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    metadata = response["generation_metadata"]
    assert metadata["api"] == "openai" and metadata["model"] == "test-api"
    if mode != "ordinary":
        assert "turn_id" not in metadata and state["undo_snapshot"] == old
        return
    turn_id = metadata["turn_id"]
    assert main.uuid.UUID(turn_id).version == 4 and state["undo_snapshot"]["turn_id"] == turn_id
    assert "memory_cache" not in state["undo_snapshot"]
    assert turn_id != payload["trace_id"]
    second = await main.conversation_turn(cid, payload)
    second_id = second["generation_metadata"]["turn_id"]
    assert second_id != turn_id
    assert await main.conversation_turn_undo(cid, {"user": scope, "turn_id": turn_id}) == {"status": "snapshot_mismatch"}
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["undo_snapshot"]["turn_id"] == second_id
    assert await main.conversation_turn_undo(cid, {"user": scope, "turn_id": second_id}) == {"status": "restored"}
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["undo_snapshot"] is None
    assert await main.conversation_turn_undo(cid, {"user": scope, "turn_id": second_id}) == {"status": "no_snapshot"}


@pytest.mark.asyncio
async def test_conversation_turn_dry_run_skips_annulment_memory_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "DryRun.db"

    class _FakeSvc(AnchorService):
        async def chat(self, *_args: object, **_kwargs: object) -> str:
            return (
                '{"working_thought":null,"annulments":[{"intention_id":"a","status":"completed"}],'
                '"rehearsal":"ok","response_target":"respond","response":"ok"}'
            )

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [{"id": "a", "text": "Ask about sleep"}],
            0,
            None,
        ),
    )
    monkeypatch.setattr(
        main,
        "_persist_annulment_memories",
        lambda **_k: (_ for _ in ()).throw(AssertionError("dry-run persisted reflection")),
    )
    monkeypatch.setattr(
        main,
        "_turn_state_write",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("dry-run wrote state")),
    )
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)

    out = await main.conversation_turn(
        "chat",
        {
            "user": {"user_id": "Marcos", "soul_id": "Siri", "conversation_id": "chat"},
            "message": "preview",
            "dry_run": True,
            "history": [],
            "prompt_override_payload": {
                "user_prompt": "prompt",
                "system_prompt": "system",
                "memory_cache": [],
                "intentions_active": [],
                "retrieve_rag": {"items": [], "categories": [], "resources": []},
            },
        },
    )

    assert out["ok"] is True
    assert out["response"] == "ok"


@pytest.mark.asyncio
async def test_atomic_session_start_returns_context_without_turn_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    anchors = [
        SimpleNamespace(anchor_role="soul", summary="I paint coastal sketches."),
        SimpleNamespace(anchor_role="user", summary="My human prefers early walks."),
    ]
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: SimpleNamespace(
        user_config=SimpleNamespace(user_name="TestHuman"),
        list_active_dossiers=lambda _scope: anchors,
        build_dossier_index=lambda _scope, **_kw: "- Sketches: our coast walks",
    ))
    state_row = {
        "digest_cursor": 0,
        "digest_cursor_source_message_id": None,
        "digest_cursor_ts": None,
        "last_memorize_at": None,
        "prior_context": "APImw memory line",
        "memory_cache": ["working thought"],
        "intentions_active": [],
        "apimw_subconscious_insight": "[subconscious] quiet note",
    }

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (state_row, "Fictional Soul card", None),
    )
    state_writes: list[dict[str, Any]] = []
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda *_a, **kwargs: (state_writes.append(dict(kwargs.get("updates") or {})) or ({}, None)),
    )

    captured: dict[str, Any] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        assert safe.get("_read_only_retrieve") is True
        assert safe.get("mental_health_addon") is False
        captured["safe"] = safe
        return {
            "ok": True,
            "result": {
                "items": [{"id": "memory:1", "memory_type": "profile", "summary": "stale retrieved item"}],
                "categories": [{"name": "Profile", "summary": "retrieved category summary"}],
                "resources": [],
            },
            "conversation_id": conversation_id,
            "prior_context": "APImw memory line",
            "memory_cache": ["working thought"],
            "intentions_active": [],
            "retrieve_ms": 1,
        }

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    out = await main.atomic_session_start(
        main.AtomicSessionStartRequest(
            user_id="Fictional User",
            soul_id="Fictional Soul",
            conversation_id="atomic-uuid",
        )
    )

    assert out["conversation_id"] == "chat:atomic-atomic-uuid"
    assert len(state_writes) == 1
    assert not (main._get_storage_dir(main._CONFIG) / "atomic_chats").exists()
    assert state_writes[0]["atomic_session_started_at"]
    assert "atomic_session_ended_at" not in state_writes[0]
    snapshot = str(out["snapshot_text"])
    assert "Fictional Soul card" in snapshot
    assert snapshot.count("I paint coastal sketches.") == 1
    assert snapshot.count("My human prefers early walks.") == 1
    assert "My Categories:\n- Sketches: our coast walks" in snapshot
    assert "retrieved category summary" in snapshot
    assert "My Memories:" not in snapshot
    assert "stale retrieved item" not in snapshot
    assert "Prior Context:" in snapshot
    assert "APImw memory line" in snapshot
    assert "My Memory Map Conversations:" not in snapshot
    assert "My Working Thoughts:" not in snapshot
    assert "My Intentions:" not in snapshot
    assert "Return STRICT JSON only" not in snapshot
    assert "response_target" not in snapshot
    assert "**remember maximum lengths and response schema**" not in snapshot
    assert "From your recent conversations above" not in snapshot
    assert captured["safe"]["queries"][-1] == {
        "role": "user",
        "content": {
            "text": "TestHuman: From your recent conversations above, choose a salient "
            "thread and retrieve memory background that would help you understand it."
        },
    }
    assert captured["safe"]["chat_name"] == "Fictional User"
    assert captured["safe"]["chat_type"] == "dm"


@pytest.mark.asyncio
@pytest.mark.parametrize("card", [None, "Character-card voice"])
async def test_prepared_reply_keeps_anchors_when_character_card_overrides_narrative(monkeypatch, card):
    anchors = [SimpleNamespace(anchor_role="soul", summary="I paint coastal sketches."),
               SimpleNamespace(anchor_role="user", summary="My human prefers early walks.")]
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _, **_kwargs: SimpleNamespace(
        user_config=SimpleNamespace(user_name="TestHuman"),
        list_active_dossiers=lambda _scope: anchors,
        build_dossier_index=lambda _scope, **_kw: "- Sketches: coast walks",
    ))
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda *args, **kwargs: (
        {"memory_cache": [], "intentions_active": []}, "Narrative voice", None,
    ))

    async def retrieve(payload, **kwargs):
        assert kwargs["anchor_context"].count("coastal sketches") == 1
        return {"ok": True, "result": {}, "memory_cache": [], "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", retrieve)
    result = await main.conversation_retrieve("chat:fictional", {
        "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "query": "sketches",
        "message": "sketches", "history": [], "build_turn_prompt": True, "soul_card": card,
    })
    system = result["turn_system_prompt"]
    assert (card or "Narrative voice") in system
    if card:
        assert "Narrative voice" not in system
    assert system.count("I paint coastal sketches.") == 1
    assert system.count("My human prefers early walks.") == 1
    assert "My Categories:\n- Sketches: coast walks" in result["turn_user_prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("claude_code", [False, True])
async def test_reply_fallback_adds_anchors_but_prepared_prompt_is_unchanged(monkeypatch, prepared, claude_code):
    captured = {"reads": 0}

    class Service(AnchorService):
        anchors = {"soul": "I paint coastal sketches.", "user": "My human prefers early walks."}

        def _get_database(self):
            captured["reads"] += 1
            return super()._get_database()

        async def chat(self, prompt, **kwargs):
            captured["system"] = kwargs["system_prompt"]
            assert bool(kwargs.get("session_id")) == claude_code
            return '{"response_target":"respond","response":"hello","rehearsal":"hello","annulments":[]}'

    service = Service()
    service._claude_code = claude_code
    original = "Prepared voice\n\n" + main._render_anchor_context(service.anchors)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _, **_kwargs: service)
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *args, **kwargs: {})
    monkeypatch.setattr(main, "_turn_state_read", lambda *args, **kwargs: (
        {"digest_cursor": 0}, "Narrative voice", None, [], [], 0, None,
    ))
    monkeypatch.setitem(main._CONFIG, "claude_code", not claude_code)
    result = await main.conversation_turn("chat:fictional", {
        "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "message": "hello",
        "history": [], "dry_run": True, "prompt_override_payload": {
            "user_prompt": "hello", "system_prompt": original if prepared else "",
            "retrieve_rag": {}, "memory_cache": [], "intentions_active": [],
        },
    })
    assert result["ok"]
    assert result["generation_metadata"] == (
        {"api": "claude_code", "model": "test-cli"} if claude_code
        else {"api": "openai", "model": "test-api"}
    )
    assert captured["reads"] == (0 if prepared else 1)
    assert captured["system"].count("I paint coastal sketches.") == 1
    assert captured["system"].count("My human prefers early walks.") == 1
    if prepared:
        assert captured["system"] == original
    else:
        assert "Narrative voice" in captured["system"]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,prefix,model_key", [
    ("openai", "openai_compat", "openai_compat_llm_model"),
    ("openai_compat", "openai_compat", "openai_compat_llm_model"),
    ("nanogpt", "openai_compat", "openai_compat_llm_model"),
    ("ollama", "ollama", "ollama_llm_model"),
    ("openrouter", "openrouter", "chat_model"),
])
async def test_atomic_chat_profile_maps_api_config(monkeypatch, provider, prefix, model_key) -> None:
    monkeypatch.setattr(
        main,
        "_CONFIG",
        {
            **main._CONFIG,
            "claude_code": False,
            "turn_response_sentences": 4,
            "debug": {"log_prompts": True},
            "llm": {
                "provider": provider,
                "base_url": "https://nano-gpt.example/v1",
                "api_key": "secret-key",
                "chat_model": "zai-org/glm-5.2",
                "context_window_tokens": 120000,
            }
        },
    )

    out = await main.atomic_chat_profile("TestOwner", "TestSoul")

    settings = {
        "memu_response_sentences": "4", "memu_log_prompts": "1",
        "provider": prefix, model_key: "zai-org/glm-5.2",
        f"{prefix}_context_length": "120000",
    }
    if provider == "ollama":
        settings["ollama_host"] = "https://nano-gpt.example/v1"
    else:
        settings[f"{prefix}_api_key"] = "secret-key"
        if prefix == "openai_compat":
            settings["openai_compat_base_url"] = "https://nano-gpt.example/v1"
    assert out == {"ok": True, "backend": "api", "settings": settings}


@pytest.mark.asyncio
async def test_atomic_chat_profile_uses_cli_without_api_settings(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "atomic_claude_session", SimpleNamespace(prepare_atomic_session=lambda data: data))
    config = {
        "claude_code": True, "claude_code_context_window_tokens": 200000,
        "claude_code_workspace": str(tmp_path), "claude_code_model": "test-cli",
        "claude_code_timeout_seconds": 600, "claude_code_effort": "high",
        "turn_response_sentences": 4, "debug": {"log_prompts": True},
        "llm": {"api_key": "must-not-leak"},
    }
    monkeypatch.setattr(main, "_CONFIG", config)
    monkeypatch.setattr(main, "_require_soul_active", lambda *_args: None)
    expected = main._atomic_chat.claude_chat_profile(config)
    out = await main.atomic_chat_profile("TestOwner", "TestSoul")
    assert out == {
        "ok": True, "backend": "claude_code", "cli": {
            "model": "test-cli", "context_window_tokens": 200000,
            "timeout_seconds": 600, "effort": "high", "fingerprint": expected["fingerprint"],
            "memu_response_sentences": 4, "memu_log_prompts": True, "admission_error": "",
        },
    }
    assert "must-not-leak" not in json.dumps(out)
    assert str(tmp_path) not in json.dumps(out)
    monkeypatch.setitem(sys.modules, "atomic_claude_session", None)
    unavailable = await main.atomic_chat_profile("TestOwner", "TestSoul")
    assert "Install or repair Atomic" in unavailable["cli"]["admission_error"]
    assert unavailable["cli"]["fingerprint"] == out["cli"]["fingerprint"]
    assert "settings" not in unavailable
    (tmp_path / "atomic_claude_session.py").write_text("def prepare_atomic_session(:\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "atomic_claude_session")
    broken = await main.atomic_chat_profile("TestOwner", "TestSoul")
    assert "Install or repair Atomic" in broken["cli"]["admission_error"]
    assert broken["cli"]["fingerprint"] == out["cli"]["fingerprint"]


@pytest.mark.asyncio
@pytest.mark.parametrize("claude_code", [False, True])
@pytest.mark.parametrize("capacity", [None, True, "200000", 0, -1, 20000, 20000.5])
async def test_atomic_chat_profile_requires_usable_capacity(monkeypatch, claude_code, capacity):
    key = "claude_code_context_window_tokens" if claude_code else "llm.context_window_tokens"
    monkeypatch.setattr(main, "_CONFIG", {
        "claude_code": claude_code, "claude_code_context_window_tokens": capacity,
        "llm": {"context_window_tokens": capacity},
    })
    monkeypatch.setattr(main, "_require_soul_active", lambda *_args: None)
    with pytest.raises(HTTPException) as error:
        await main.atomic_chat_profile("TestOwner", "TestSoul")
    assert error.value.status_code == 409
    assert key in error.value.detail


@pytest.mark.asyncio
async def test_atomic_prompt_log_pretty_logs_unescaped_content(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "_LOG_PROMPTS", True)
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    out = await main.atomic_prompt_log(
        main.AtomicPromptLogRequest(
            conversation_id="chat:atomic-1",
            model="glm",
            messages=[{"role": "user", "content": 'Say "hi".'}],
        )
    )

    assert out == {"ok": True, "logged": True}
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert 'Say "hi".' in text
    assert '\\"hi\\"' not in text


@pytest.mark.asyncio
async def test_atomic_memory_search_threads_scope_and_since_days(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        async def graph_search(self, query: str, **kwargs: Any) -> dict[str, Any]:
            captured["query"] = query
            captured.update(kwargs)
            return {"nodes": [{"id": "memory:m1", "summary": "sushi"}], "count": 1}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    out = await _route_endpoint("atomic_memory_search")(
        q="sushi",
        user_id="TestOwner",
        soul_id="TestSoul",
        limit=3,
        mode="hybrid",
        threshold=0.3,
        since_days=7,
        memory_only=True,
        exclude_entity_id="entity-1",
        exclude_category_id="category-1",
    )

    assert out["nodes"][0]["id"] == "memory:m1"
    assert captured == {
        "query": "sushi",
        "where": {"user_id": "TestOwner", "soul_id": "TestSoul"},
        "limit": 3,
        "mode": "hybrid",
        "threshold": 0.3,
        "since_days": 7,
        "memory_only": True,
        "exclude_entity_id": "entity-1",
        "exclude_category_id": "category-1",
    }

    captured.clear()
    await _route_endpoint("atomic_memory_search")(q="plain", user_id="TestOwner", soul_id="TestSoul")
    assert captured["memory_only"] is False
    assert captured["threshold"] is None
    assert captured["exclude_entity_id"] is None
    assert captured["exclude_category_id"] is None


@pytest.mark.asyncio
async def test_atomic_canvas_source_threads_scope_and_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        def graph_atomic_canvas_source(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "atoms": [{"id": "memory:m1", "embedding_f32_le_b64": "AACAPwAAAAA="}],
                "edges": [{"source": "memory:m1", "target": "memory:m2", "weight": 0.8}],
                "count": 1,
                "total_count": 1,
            }

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    out = await _route_endpoint("atomic_memory_canvas_source")(user_id="TestOwner", soul_id="TestSoul", limit=7)

    assert out["edges"][0]["weight"] == 0.8
    assert out["atoms"][0]["embedding_f32_le_b64"] == "AACAPwAAAAA="
    assert "embedding" not in out["atoms"][0]
    assert captured == {"where": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "limit": 7}


@pytest.mark.asyncio
async def test_atomic_entities_threads_scope_and_returns_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeSvc:
        def graph_atomic_entities(self, **kwargs: Any) -> dict[str, Any]:
            captured.append(("list", kwargs))
            return {"entities": [{"id": "e1", "name": "ExampleEntity"}], "total_count": 1}

        def graph_atomic_entity(self, entity_id: str, **kwargs: Any) -> dict[str, Any] | None:
            captured.append((entity_id, kwargs))
            return {"id": entity_id, "name": "ExampleEntity", "memories": []} if entity_id == "e1" else None

        def graph_create_entity(self, name: str, entity_type: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("create", {"name": name, "entity_type": entity_type, **kwargs}))
            return {"id": "e2", "name": name}

        def graph_update_entity(self, entity_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("update", {"entity_id": entity_id, **kwargs}))
            return {"id": entity_id, "name": kwargs["name"]}

        def graph_preview_entity_merge(self, entity_id: str, duplicate_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("preview_merge", {"entity_id": entity_id, "duplicate_id": duplicate_id, **kwargs}))
            return {"can_merge": True}

        def graph_merge_entities(self, entity_id: str, duplicate_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("merge", {"entity_id": entity_id, "duplicate_id": duplicate_id, **kwargs}))
            return {"id": entity_id}

        def graph_set_entity_ignored(self, entity_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("set_ignored", {"entity_id": entity_id, **kwargs}))
            return {"id": entity_id, "ignored": kwargs["ignored"]}

        def graph_delete_entity(self, entity_id: str, **kwargs: Any) -> None:
            captured.append(("delete", {"entity_id": entity_id, **kwargs}))

        def graph_attach_entity(self, memory_id: str, entity_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("attach", {"memory_id": memory_id, "entity_id": entity_id, **kwargs}))
            return {"id": f"memory:{memory_id}"}

        def graph_detach_entity(self, memory_id: str, entity_id: str, **kwargs: Any) -> dict[str, Any]:
            captured.append(("detach", {"memory_id": memory_id, "entity_id": entity_id, **kwargs}))
            return {"id": f"memory:{memory_id}"}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    listing = await _route_endpoint("atomic_memory_entities")(user_id="TestOwner", soul_id="TestSoul")
    detail = await _route_endpoint("atomic_memory_entity")(entity_id="e1", user_id="TestOwner", soul_id="TestSoul")
    created = await _route_endpoint("atomic_create_entity")(
        user_id="TestOwner",
        soul_id="TestSoul",
        payload={"name": "New Library", "entity_type": "WhatsApp integration library"},
    )
    updated = await _route_endpoint("atomic_update_entity")(
        entity_id="e1",
        user_id="TestOwner",
        soul_id="TestSoul",
        payload={"name": "Renamed"},
    )
    preview = await _route_endpoint("atomic_preview_entity_merge")("e1", "e2", "TestOwner", "TestSoul")
    merged = await _route_endpoint("atomic_merge_entities")(
        "e1", "TestOwner", "TestSoul", {"duplicate_entity_id": "e2"}
    )
    ignored = await _route_endpoint("atomic_ignore_entity")("e1", "TestOwner", "TestSoul")
    restored = await _route_endpoint("atomic_restore_entity")("e1", "TestOwner", "TestSoul")
    deleted = await _route_endpoint("atomic_delete_entity")("e2", "TestOwner", "TestSoul")
    attached = await _route_endpoint("atomic_attach_entity")("m1", "e1", "TestOwner", "TestSoul")
    detached = await _route_endpoint("atomic_detach_entity")("m1", "e1", "TestOwner", "TestSoul")

    assert listing["total_count"] == 1
    assert detail["id"] == "e1"
    assert preview["can_merge"] is True
    assert merged["id"] == "e1"
    assert ignored["ignored"] is True
    assert restored["ignored"] is False
    assert deleted == {"ok": True, "entity_id": "e2"}
    assert created["id"] == "e2"
    assert updated["name"] == "Renamed"
    assert attached["id"] == "memory:m1"
    assert detached["id"] == "memory:m1"
    assert captured == [
        ("list", {"where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("e1", {"where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("create", {"name": "New Library", "entity_type": "WhatsApp integration library", "aliases": None, "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("update", {"entity_id": "e1", "name": "Renamed", "entity_type": None, "aliases": None, "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("preview_merge", {"entity_id": "e1", "duplicate_id": "e2", "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("merge", {"entity_id": "e1", "duplicate_id": "e2", "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("set_ignored", {"entity_id": "e1", "ignored": True, "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("set_ignored", {"entity_id": "e1", "ignored": False, "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("delete", {"entity_id": "e2", "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("attach", {"memory_id": "m1", "entity_id": "e1", "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
        ("detach", {"memory_id": "m1", "entity_id": "e1", "where": {"user_id": "TestOwner", "soul_id": "TestSoul"}}),
    ]
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_entity")(entity_id="missing", user_id="TestOwner", soul_id="TestSoul")
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_atomic_entity_update_rejects_description_only(
) -> None:
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_update_entity")("e1", "user", "soul", {"description": "legacy"})
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_atomic_entity_merge_maps_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeSvc:
        def graph_merge_entities(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise EntityMergeConflictError({"id": "e1"}, {"id": "e2"}, ["states differ"])

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_merge_entities")("e1", "TestOwner", "TestSoul", {"duplicate_entity_id": "e2"})

    assert exc.value.status_code == 409
    assert exc.value.detail["conflicts"] == ["states differ"]


@pytest.mark.asyncio
async def test_atomic_entity_action_maps_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeSvc:
        def graph_delete_entity(self, *_args: Any, **_kwargs: Any) -> None:
            raise EntityActionConflictError(["Graph references: 1"])

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_delete_entity")("e1", "user", "soul")

    assert exc.value.status_code == 409
    assert exc.value.detail["conflicts"] == ["Graph references: 1"]


@pytest.mark.asyncio
async def test_atomic_entities_require_scope() -> None:
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_entities")(user_id="", soul_id="TestSoul")
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_atomic_canvas_source_threads_atom_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        def graph_atomic_canvas_source(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"atoms": [], "edges": [], "count": 0, "total_count": 0}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    await _route_endpoint("atomic_memory_canvas_source")(
        user_id="TestOwner",
        soul_id="TestSoul",
        atom_ids="memory:a, category:b",
    )

    assert captured["atom_ids"] == {"memory:a", "category:b"}


@pytest.mark.asyncio
async def test_atomic_canvas_source_post_threads_atom_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        def graph_atomic_canvas_source(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"atoms": [], "edges": [], "count": 0, "total_count": 0}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    await _route_endpoint("atomic_memory_canvas_source_post")({
        "user_id": "TestOwner",
        "soul_id": "TestSoul",
        "atom_ids": ["memory:a", "category:b"],
    })

    assert captured["atom_ids"] == {"memory:a", "category:b"}


@pytest.mark.asyncio
async def test_atomic_canvas_source_requires_scope() -> None:
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_canvas_source")(user_id="", soul_id="TestSoul")

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_atomic_neighborhood_threads_scope_and_404(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        def graph_atomic_neighborhood(self, item_id: str, **kwargs: Any) -> dict[str, Any] | None:
            captured["item_id"] = item_id
            captured.update(kwargs)
            if item_id == "memory:missing":
                return None
            return {"center_atom_id": item_id, "nodes": [{"id": item_id, "depth": 0}], "edges": []}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    out = await _route_endpoint("atomic_memory_neighborhood")(
        item_id="memory:m1",
        user_id="TestOwner",
        soul_id="TestSoul",
        depth=2,
        min_similarity=0.7,
    )

    assert out["nodes"][0]["depth"] == 0
    assert captured == {
        "item_id": "memory:m1",
        "where": {"user_id": "TestOwner", "soul_id": "TestSoul"},
        "depth": 2,
        "min_similarity": 0.7,
        "similarity_limit": 5,
    }
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_neighborhood")(item_id="memory:missing", user_id="TestOwner", soul_id="TestSoul")
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_atomic_similar_threads_scope_and_404(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeSvc:
        def graph_atomic_similar(self, item_id: str, **kwargs: Any) -> list[dict[str, Any]] | None:
            captured["item_id"] = item_id
            captured.update(kwargs)
            if item_id == "memory:missing":
                return None
            return [{"id": "memory:m2", "similarity_score": 0.9}]

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    out = await _route_endpoint("atomic_memory_similar")(
        item_id="memory:m1",
        user_id="TestOwner",
        soul_id="TestSoul",
        limit=3,
        min_similarity=0.8,
    )

    assert out == [{"id": "memory:m2", "similarity_score": 0.9}]
    assert captured == {
        "item_id": "memory:m1",
        "where": {"user_id": "TestOwner", "soul_id": "TestSoul"},
        "limit": 3,
        "min_similarity": 0.8,
    }
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_similar")(item_id="memory:missing", user_id="TestOwner", soul_id="TestSoul")
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_atomic_similar_requires_scope() -> None:
    with pytest.raises(main.HTTPException) as exc:
        await _route_endpoint("atomic_memory_similar")(item_id="memory:m1", user_id="", soul_id="TestSoul")

    assert exc.value.status_code == 400


def test_atomic_source_label_and_heading() -> None:
    from app.services import turn_contract

    assert main._message_log.derive_source_label("chat:atomic-abc") == "atomic"
    rendered = turn_contract.build_conversations_block(
        history=[{"role": "user", "content": "Fictional evidence"}], conversation_id="chat:atomic-abc",
    )
    assert rendered.startswith("My Memory Map Conversations:\n")
    assert main._message_log.derive_source_label("chat:plain") == "sillytavern"


def test_replika_snapshot_uses_shared_source_dispatch(tmp_path: Path) -> None:
    conversation_id = "replika:dm:Fictional-Soul:2026"
    main._conversation_sources.persist_chat_history_snapshot(
        storage_dir=tmp_path,
        user_id="Fictional User",
        soul_id="Fictional Soul",
        conversation_id=conversation_id,
        history=[
            {"role": "user", "name": "Fictional User", "content": "Earlier", "ts_ms": 1},
            {"role": "assistant", "name": "Fictional Soul", "content": "Later", "ts_ms": 2},
        ],
        chat_name="Fictional Soul",
        source_label="replika",
    )

    def load(cursor: int) -> list[dict[str, object]]:
        return main._load_tail_for_source_conversation(
            conversation_id=conversation_id,
            user_id="Fictional User",
            soul_id="Fictional Soul",
            since_cursor=cursor,
            recent_fallback_messages=0,
            storage_dir=tmp_path,
            hermes_home_path=None,
            sessions_index_path=None,
            state_db_path=None,
        )

    rows = load(-1)
    assert [row["content"] for row in rows] == ["Earlier", "Later"]
    assert [row["source_conversation_index"] for row in rows] == [0, 1]
    assert {row["source_label"] for row in rows} == {"replika"}
    assert load(1) == []


@pytest.mark.asyncio
async def test_atomic_session_end_records_only_recap_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    storage_dir = tmp_path / "resources"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    monkeypatch.setattr(main, "_get_storage_dir", lambda *_a, **_k: storage_dir)

    req = main.AtomicSessionEndRequest(
        user_id="u",
        soul_id="Echo",
        conversation_id="chat:atomic-c1",
        activity_recap="We reviewed memory summaries.",
        transcript=[
            {"role": "system", "content": "hidden"},
            {"role": "user", "content": "hello", "created_at": "2026-07-03T00:00:00+00:00"},
            {"role": "tool", "content": "search_atoms complete", "created_at": "2026-07-03T00:00:00.500000+00:00"},
            {"role": "assistant", "content": "hi", "created_at": "2026-07-03T00:00:01+00:00"},
            {
                "role": "user",
                "content": "This Atomic session is ending. Write a recap of your activity is wording I want to discuss.",
                "created_at": "2026-07-03T00:00:02+00:00",
            },
            {"role": "assistant", "content": "We discussed that quoted wording.", "created_at": "2026-07-03T00:00:03+00:00"},
        ],
    )

    with pytest.raises(HTTPException, match="activity_recap is required"):
        await main.atomic_session_end(req.model_copy(update={"activity_recap": " "}))
    out = await main.atomic_session_end(req)
    again = await main.atomic_session_end(req)

    assert out["status"] == "ended"
    assert out["activity_recorded"] is True
    assert again["status"] == "already_ended"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        row = main._conversation_state_row(con, "chat:atomic-c1")
        state = main._conversation_state_from_row(row)
        activity_rows = con.execute("SELECT conversation_id, content FROM activity_messages").fetchall()
    finally:
        con.close()
    assert state is not None
    assert state["atomic_session_ended_at"]
    assert [(row["conversation_id"], row["content"]) for row in activity_rows] == [
        ("activity:dm:Atomic", "We reviewed memory summaries.")
    ]

    later_at = (datetime.fromisoformat(state["atomic_session_ended_at"]) + timedelta(seconds=1)).isoformat()
    later = await main.atomic_session_end(
        main.AtomicSessionEndRequest(
            user_id="u",
            soul_id="Echo",
            conversation_id="chat:atomic-c1",
            activity_recap="We reviewed one more memory.",
            transcript=[
                *req.transcript,
                {"role": "user", "content": "one more", "created_at": later_at},
                {"role": "assistant", "content": "done", "created_at": later_at},
            ],
        )
    )
    assert later["status"] == "already_ended"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        activity_rows = con.execute(
            "SELECT conversation_id, content FROM activity_messages ORDER BY source_conversation_index"
        ).fetchall()
    finally:
        con.close()
    assert [(row["conversation_id"], row["content"]) for row in activity_rows] == [
        ("activity:dm:Atomic", "We reviewed memory summaries."),
    ]

    assert not (storage_dir / "atomic_chats").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("send_conversation,send_summary", [(False, True), (True, False), (True, True), (False, False)])
async def test_atomic_end_choices_publish_selected_history_once(send_conversation, send_summary):
    from httpx import ASGITransport, AsyncClient

    scope = {"user_id": "Fictional Gardener", "soul_id": "Alder"}
    cid = "chat:atomic-greenhouse"
    recap = "We planned a greenhouse for the community garden."
    dialogue = ["Let's build a greenhouse.", "We can start next spring."]
    transcript = [
        {"role": "system", "content": "internal instructions"},
        {"role": "user", "content": dialogue[0], "created_at": "2026-01-01T09:00:00Z"},
        {"role": "tool", "content": "internal tool result"},
        {"role": "soul", "message": dialogue[1], "received_at": "2026-01-01T09:00:01Z"},
    ]
    request = {
        **scope, "conversation_id": cid,
        "send_conversation": send_conversation, "send_summary": send_summary,
        **({"transcript": transcript} if send_conversation else {}),
        **({"activity_recap": recap} if send_summary else {}),
    }
    expected = (dialogue if send_conversation else []) + ([recap] if send_summary else [])
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://127.0.0.1") as client:
        url = "/integration/atomic/session_end"
        invalid = await client.post(url, json={**request, "send_conversation": "true"})
        assert invalid.status_code == 422
        if send_conversation and send_summary:
            no_recap = await client.post(url, json={**request, "activity_recap": None})
            assert no_recap.status_code == 400
        assert (await client.post(url, json=request)).json()["status"] == "ended"
        restart = await client.post("/integration/atomic/session_start", json={**scope, "conversation_id": cid})
        assert restart.status_code == 409
        assert "sitting has ended" in restart.json()["detail"]
        assert (await client.post(url, json=request)).json()["status"] == "already_ended"
        conflicting = {
            **request, "send_conversation": True, "send_summary": True,
            "activity_recap": "Different summary",
            "transcript": [{"role": "user", "content": "Different dialogue", "created_at": "2099-01-01T00:00:00Z"}],
        }
        assert (await client.post(url, json=conflicting)).json()["status"] == "already_ended"

    context = main._cross_history._load_cross_tail_for_ai(**scope, conversation_id="chat:atomic-next")
    assert sorted(row["content"] for row in context) == sorted(expected)
    meter = await main.diag_memorize_pending(**scope)
    assert meter["source_warning"] is None
    assert meter["summed_unmemorized_tokens"] == main._estimate_tokens([{"content": text} for text in expected])
    payload = main._saved_memorize_payload(cid, **scope)
    assert sorted(row["content"] for row in (payload or {}).get("conversation", [])) == sorted(expected)
    fresh = main._build_cross_conversation_payload(
        "chat:st-greenhouse", scope["user_id"], scope["soul_id"], {}, [], -1, strict_sources=True,
    )
    assert sorted(row["content"] for row in (fresh or {}).get("conversation", [])) == sorted(expected)
    cursors = (payload or {}).get("_final_cursors", {})
    assert (cid in cursors) is send_conversation
    assert ("activity:dm:Alder" in cursors) is send_summary
    if send_conversation:
        assert [(row["role"], row["source_conversation_index"]) for row in payload["conversation"]
                if row["source_conversation_id"] == cid] == [("user", 0), ("assistant", 1)]
        assert not main._memorize_targets_complete(**scope, targets={cid: cursors[cid]})
        main._write_conversation_state(cid, **scope, updates={
            "digest_cursor": cursors[cid]["cursor"], "last_memorize_at": "2026-01-02T00:00:00Z",
        })
        assert main._memorize_targets_complete(**scope, targets={cid: cursors[cid]})
        remaining = main._saved_memorize_payload(cid, **scope)
        assert cid not in (remaining or {}).get("_final_cursors", {})
        other_scope = {**scope, "soul_id": "Cedar"}
        assert not main._cross_history._load_cross_tail_for_ai(**other_scope, conversation_id="chat:atomic-next")
        assert main._saved_memorize_payload(cid, **other_scope) is None
    snapshot = main._get_storage_dir(main._CONFIG) / "atomic_chats"
    assert snapshot.exists() is send_conversation


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [None, "not json", '{"history":[{"role":"user","content":"Private dialogue"}]}'])
async def test_atomic_legacy_history_cannot_affect_selection(snapshot):
    scope = {"user_id": "TestOwner", "soul_id": "Birch"}
    cid = "chat:atomic-old"
    recap = "I reviewed the fictional garden plan."
    main._record_activity_message(**scope, platform_name="Atomic", recap=recap)
    before = await main.diag_memorize_pending(**scope)
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": True})
    main._write_conversation_state("chat:atomic-off", **scope, updates={
        "memorize_chat": False, "rolling_summary": "Private rolling summary",
    })
    if snapshot is not None:
        directory, _, _ = main._memorize_endpoint.resolve_chat_storage_dir(
            main._get_storage_dir(main._CONFIG) / "atomic_chats", "TestOwner", "Birch", cid)
        directory.mkdir(parents=True)
        (directory / "latest_history.json").write_text(snapshot)

    after = await main.diag_memorize_pending(**scope)
    assert after["source_warning"] is None
    assert after["summed_unmemorized_tokens"] == before["summed_unmemorized_tokens"] > 0
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        con.row_factory = sqlite3.Row
        context = main._cross_history._load_cross_tail_with_activities_from_sources(con, **scope)
        assert [(row["conversation_id"], row["content"]) for row in context] == [("activity:dm:Atomic", recap)]
        assert not main._read_background_rolling_summaries_from_conversations(con)
    failure = {"targets": {cid: {"cursor": 9}}, "filing_policy": {cid: True}}
    payload = main._saved_memorize_payload(cid, **scope, failure=failure)
    assert [row["content"] for row in payload["conversation"]] == [recap]
    assert set(payload["_final_cursors"]) == {"activity:dm:Birch"}
    assert main._memorize_targets_complete(**scope, targets=failure["targets"])
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        con.execute("UPDATE conversations SET atomic_send_conversation = 2 WHERE conversation_id = ?", (cid,))
    assert main._memorize_targets_complete(**scope, targets=failure["targets"])


@pytest.mark.asyncio
async def test_atomic_session_end_rolls_back_publication_when_end_marker_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_state = main._write_conversation_state
    req = main.AtomicSessionEndRequest(
        user_id="Fictional User",
        soul_id="Fictional Soul",
        conversation_id="chat:atomic-rollback",
        send_conversation=True,
        activity_recap="I reviewed a fictional memory.",
        transcript=[
            {"role": "user", "content": "hello", "created_at": "2026-07-03T00:00:00+00:00"},
            {"role": "assistant", "content": "hi", "created_at": "2026-07-03T00:00:01+00:00"},
        ],
    )
    scope = {"user_id": req.user_id, "soul_id": req.soul_id}
    db_path = main._sqlite_current_path(**scope)

    def fail_after_state_write(*args, **kwargs):
        write_state(*args, **kwargs)
        raise RuntimeError("marker failed")

    monkeypatch.setattr(main, "_write_conversation_state", fail_after_state_write)
    with pytest.raises(RuntimeError, match="marker failed"):
        await main.atomic_session_end(req)

    con = main._sqlite_connect(db_path)
    try:
        assert con.execute("SELECT content FROM activity_messages").fetchall() == []
    finally:
        con.close()

    assert list((main._get_storage_dir(main._CONFIG) / "atomic_chats").rglob("latest_history.json"))
    assert not main._cross_history._load_cross_tail_for_ai(**scope, conversation_id="chat:atomic-next")
    assert main._saved_memorize_payload(req.conversation_id, **scope) is None

    monkeypatch.setattr(main, "_write_conversation_state", write_state)
    assert (await main.atomic_session_end(req))["status"] == "ended"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        activity_rows = con.execute("SELECT content FROM activity_messages").fetchall()
        state = main._conversation_state_from_row(
            main._conversation_state_row(con, "chat:atomic-rollback")
        )
    finally:
        con.close()
    assert [row["content"] for row in activity_rows] == ["I reviewed a fictional memory."]
    assert state is not None
    assert state["atomic_session_ended_at"]
    assert {row["content"] for row in main._saved_memorize_payload(req.conversation_id, **scope)["conversation"]} == {
        "hello", "hi", "I reviewed a fictional memory.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("send_conversation,send_summary", [(False, True), (True, False), (True, True), (False, False)])
async def test_atomic_session_end_skips_recap_for_empty_session(
    send_conversation: bool,
    send_summary: bool,
) -> None:
    req = main.AtomicSessionEndRequest(
        user_id="Fictional User",
        soul_id="Alder",
        conversation_id="chat:atomic-empty",
        send_conversation=send_conversation,
        send_summary=send_summary,
        activity_recap=None if send_summary else "Unchecked summary.",
    )
    out = await main.atomic_session_end(req)
    assert out["status"] == "ended"
    assert out["activity_recorded"] is False
    assert (await main.atomic_session_end(req))["status"] == "already_ended"
    assert main._saved_memorize_payload(req.conversation_id, user_id=req.user_id, soul_id=req.soul_id) is None


@pytest.mark.asyncio
async def test_conversation_retrieve_read_only_skips_sillytavern_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(
        main._conversation_sources,
        "persist_sillytavern_history_snapshot",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("snapshot write must be suppressed")),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {
            "ok": True,
            "result": {},
            "conversation_id": conversation_id,
            "intentions_active": [],
        }

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    out = await main.conversation_retrieve(
        "chat:atomic-1",
        {
            "user": {"user_id": "u1", "soul_id": "Echo"},
            "message": "latest",
            "query": "latest",
            "history": [{"role": "user", "content": "latest"}],
            "queries": [{"role": "message", "content": {"text": "latest"}}],
            "_read_only_retrieve": True,
        },
    )

    assert out["ok"] is True


@pytest.mark.asyncio
async def test_run_retrieve_read_only_skips_state_write_and_procedural_ingest(tmp_path: Path) -> None:
    database = tmp_path / "TestSoul.db"
    souls.publish_soul_db(database, "TestOwner", settings={"mental_health_addon": True})

    class FakeService(AnchorService):
        async def retrieve(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"needs_retrieval": True, "mental_health_query": "grounding"}

        async def embed(self, *_args: Any, **_kwargs: Any) -> list[list[float]]:
            return [[0.0]]

    class FakeProcedural:
        expected_embedding_model: str | None = None

        async def ingest(self, *_args, **_kwargs):
            pytest.fail("Read-only retrieval must not ingest guidance")

        def lookup(self, *_args: Any, **kwargs: Any) -> list[Any]:
            self.expected_embedding_model = kwargs.get("expected_embedding_model")
            return [({"id": "grounding", "summary": "Pause and breathe."}, 0.8)]

    procedural = FakeProcedural()
    out = await retrieve_orchestration._run_retrieve(
        {
            "user": {"user_id": "u", "soul_id": "s"},
            "query": "hello",
            "_read_only_retrieve": True,
        },
        conversation_id="chat:atomic-1",
        safe_payload=lambda p: dict(p),
        extract_conversation_id=lambda _p: None,
        get_service_from_payload=lambda _p: FakeService(),
        parse_as_of_datetime=lambda _v: None,
        sqlite_current_path=lambda *_a, **_k: database,
        sqlite_connect=sqlite3.connect,
        sqlite_ensure_conversation_state_schema=lambda *_a, **_k: None,
        conversation_state_from_row=lambda *_a, **_k: None,
        conversation_state_row=lambda *_a, **_k: None,
        soul_state_read=lambda *_a, **_k: {},
        write_conversation_state=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("state write must be suppressed")),
        procedural_module=procedural,
        procedural_yaml_dir=lambda _cfg: tmp_path,
        procedural_db_path=lambda _cfg: tmp_path / "procedural.db",
        config={
            "llm": {"embedding": {}},
        },
        logger=SimpleNamespace(exception=lambda *_a, **_k: None),
    )

    assert out["ok"] is True
    assert procedural.expected_embedding_model == "gemini-embedding-2"
    assert out["result"]["items"] == [{
        "id": "grounding", "summary": "Pause and breathe.", "memory_type": "procedural", "score": 0.8,
    }]


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_cache", [False, True])
@pytest.mark.parametrize("failure", ["provider", "short_response"])
async def test_run_retrieve_recovers_failed_procedural_ingest(
    tmp_path, monkeypatch, caplog, existing_cache, failure,
):
    from fastapi.testclient import TestClient

    main._sqlite_current_path("TestOwner", "TestSoul")
    assert TestClient(main.app).patch(
        "/souls/TestSoul/settings", json={"mental_health_addon": True},
    ).status_code == 200
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "mental_health.yaml"
    database = tmp_path / "procedural.db"
    monkeypatch.setitem(main._CONFIG, "procedural", {"yaml_dir": str(corpus), "db_path": str(database)})

    class FakeService(AnchorService):
        llm_profiles = SimpleNamespace(profiles={"embedding": SimpleNamespace(
            embed_model=retrieve_orchestration.EMBEDDING_MODEL,
        )})
        failure = None
        corpus_calls = 0

        async def retrieve(self, *_args, **_kwargs):
            return {"items": [], "mental_health_query": "Fictional query"}

        async def embed(self, texts, **_kwargs):
            if len(texts) == 2:
                self.corpus_calls += 1
                fail, self.failure = self.failure, None
                if fail == "provider":
                    raise RuntimeError("Fictional embedding outage")
                if fail == "short_response":
                    return [[1.0, 0.0]]
            return [[1.0, 0.0] for _ in texts]

    svc = FakeService()
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: svc)
    source.write_text("- id: a\n  summary: Original guidance\n- id: b\n  summary: Other original guidance\n")
    if existing_cache:
        await main._procedural.ingest(svc, database, corpus)
    source.write_text("- id: a\n  summary: Updated guidance\n- id: b\n  summary: Other updated guidance\n")
    # Old source timestamps must not disguise missing or uncommitted content.
    os.utime(source, (1, 1))
    svc.failure = failure
    payload = {"query": "hello", "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}}

    first = await main._run_retrieve(payload)
    assert [item["summary"] for item in first["result"]["items"]] == (["Original guidance"] if existing_cache else [])
    assert "procedural ingest failed" in caplog.text
    with sqlite3.connect(database) as con:
        assert con.execute("SELECT id, summary FROM procedural_memory_items ORDER BY id").fetchall() == (
            [("a", "Original guidance"), ("b", "Other original guidance")] if existing_cache else []
        )

    second = await main._run_retrieve(payload)
    assert second["result"]["items"][0]["summary"] == "Updated guidance"
    corpus_calls = svc.corpus_calls
    third = await main._run_retrieve(payload)
    assert third["result"]["items"][0]["summary"] == "Updated guidance"
    assert svc.corpus_calls == corpus_calls, "Unchanged guidance must not be re-embedded"


@pytest.mark.asyncio
async def test_run_retrieve_reads_soul_state_before_conversation_exists(tmp_path: Path) -> None:
    database = tmp_path / "FictionalSoul.db"
    database.touch()

    class FakeService(AnchorService):
        async def retrieve(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"items": []}

    out = await retrieve_orchestration._run_retrieve(
        {"user": {"user_id": "u", "soul_id": "s"}, "query": "hello"},
        conversation_id="chat:new",
        safe_payload=lambda p: dict(p),
        extract_conversation_id=lambda _p: None,
        get_service_from_payload=lambda _p: FakeService(),
        parse_as_of_datetime=lambda _v: None,
        sqlite_current_path=lambda *_a, **_k: database,
        sqlite_connect=sqlite3.connect,
        sqlite_ensure_conversation_state_schema=lambda *_a, **_k: None,
        conversation_state_from_row=lambda *_a, **_k: None,
        conversation_state_row=lambda *_a, **_k: None,
        soul_state_read=lambda _con: {
            "intentions_active": [{"id": "write-letter", "text": "Write a letter"}]
        },
        write_conversation_state=lambda *_a, **_k: None,
        procedural_module=SimpleNamespace(),
        procedural_yaml_dir=lambda _cfg: tmp_path,
        procedural_db_path=lambda _cfg: tmp_path / "procedural.db",
        config={},
        logger=SimpleNamespace(exception=lambda *_a, **_k: None),
    )

    assert out["intentions_active"] == [{"id": "write-letter", "text": "Write a letter"}]


def test_format_all_chat_history_for_ai_merges_current_and_cross_chats() -> None:
    rendered = main._format_all_chat_history_for_ai(
        current_history=[
            {
                "role": "user",
                "name": "Marcos",
                "content": "current hello",
                "ts_ms": 1_770_000_000_000,
            }
        ],
        cross_tail=[
            {
                "conversation_id": "sillytavern:Siri",
                "role": "assistant",
                "speaker": "Siri",
                "chat_name": "Siri",
                "content": "cross hello",
                "received_at": "2026-05-08T11:00:00+00:00",
            }
        ],
        conversation_id="whatsapp:group:family@g.us",
        soul_id="Siri",
        chat_label="[group][Household Group]",
    )

    assert "My SillyTavern Conversations:" in rendered
    assert "[dm][Siri]" in rendered
    assert "[Siri] cross hello" in rendered
    assert "My WhatsApp Conversations:" in rendered
    assert "[group][Household Group] \u2190 current chat" in rendered
    assert "[Marcos] current hello" in rendered


@pytest.mark.parametrize("multiple_selected_chats", [False, True])
@pytest.mark.parametrize("identity_fields", ["index", "id", "both"])
def test_format_all_chat_history_for_ai_can_render_without_current_chat_marker(
    monkeypatch, multiple_selected_chats, identity_fields,
) -> None:
    monkeypatch.setattr("app.services.message_log._load_whatsapp_directory_names", lambda: {})
    primary_id = "whatsapp:group:fictional@g.us"
    foreign_id = "sillytavern:fictional"

    def row(cid, index, content, timestamp):
        message = {"conversation_id": cid, "source_conversation_id": cid, "role": "user",
                   "speaker": "FictionalUser", "content": content, "received_at": timestamp}
        if identity_fields in {"index", "both"}:
            message["source_conversation_index"] = index
        if identity_fields in {"id", "both"}:
            message["source_message_id"] = f"message-{index}"
        return message

    selected = row(primary_id, 0, "window hello", "2026-01-01T02:00:00+02:00")
    newer = row(primary_id, 1, "newer primary", "2026-01-01T00:01:00Z")
    older_foreign = row(foreign_id, 0, "older foreign", "2026-01-01T00:00:00Z")
    foreign = row(foreign_id, 1, "cross hello", "2026-01-01T00:00:00Z")
    newer_foreign = row(foreign_id, 2, "newer foreign", "2026-01-01T00:01:00Z")
    newer_foreign.pop("received_at")
    newer_foreign["ts_ms"] = 1_767_225_660_000
    repeated = row(foreign_id, 3, "cross hello", "2026-01-01T00:02:00Z")
    anonymous = {"conversation_id": foreign_id, "role": "user", "content": "unidentified evidence"}
    history = [selected, *([foreign] if multiple_selected_chats else [])]
    original_history = json.loads(json.dumps(history))
    overlap = selected | {"conversation_id": f"{primary_id}:thread", "source_conversation_id": f"{primary_id}:thread"}
    stale_copy = overlap | {"content": "display-floor copy"}
    if identity_fields == "both":
        overlap.pop("source_conversation_index")
        stale_copy.pop("source_message_id")
    rendered = main._format_all_chat_history_for_ai(
        current_history=history,
        cross_tail=[repeated, newer, overlap, stale_copy, newer_foreign, older_foreign, foreign, anonymous, dict(anonymous)],
        conversation_id=primary_id,
        soul_id="TestSoul",
        chat_label="[group][Fictional Group]",
        mark_current_chat=False,
        memory_context=True,
    )

    assert "current chat" not in rendered
    assert rendered.count("window hello") == 1
    assert "display-floor copy" not in rendered
    assert rendered.count("cross hello") == 2
    assert rendered.count("unidentified evidence") == 2
    assert rendered.index("window hello") < rendered.index("newer primary")
    assert rendered.index("cross hello") < rendered.index("newer foreign") < rendered.rindex("cross hello")
    if identity_fields != "id":
        assert rendered.index("older foreign") < rendered.index("cross hello")
    if not multiple_selected_chats:
        assert "[group][Fictional Group]" in rendered
    assert history == original_history


def test_format_all_chat_history_marked_render_leaves_tail_rows_unchanged(monkeypatch) -> None:
    monkeypatch.setattr("app.services.message_log._load_whatsapp_directory_names", lambda: {})
    foreign = {"conversation_id": "sillytavern:foreign", "source_conversation_index": 0,
               "role": "user", "content": "Fictional floor evidence"}
    rendered = main._format_all_chat_history_for_ai(
        current_history=[{"role": "user", "content": "Fictional current evidence"}],
        cross_tail=[foreign, dict(foreign)], conversation_id="sillytavern:primary", soul_id="TestSoul",
    )
    assert rendered.count("Fictional floor evidence") == 2
    assert rendered.count("current chat") == 1


def test_format_all_chat_history_for_ai_uses_current_user_name_not_prior_speaker() -> None:
    rendered = main._format_all_chat_history_for_ai(
        current_history=[
            {
                "role": "user",
                "name": "Marcos",
                "content": "I don't know the outcome of immigration.",
            }
        ],
        cross_tail=[],
        conversation_id="whatsapp:group:18322935409-1579788049@g.us",
        soul_id="Siri",
        chat_label="[group][Familia]",
        current_user_text="We're going to the gym now.",
        current_user_name="Raquel",
    )

    assert "[group][Familia] \u2190 current chat" in rendered
    assert "[Marcos] I don't know the outcome of immigration." in rendered
    assert "[Raquel] We're going to the gym ..." in rendered


def test_format_all_chat_history_for_ai_places_activities_before_chats() -> None:
    rendered = main._format_all_chat_history_for_ai(
        current_history=[
            {
                "role": "user",
                "name": "User A",
                "content": "current hello",
                "ts_ms": 1_770_000_000_000,
            }
        ],
        cross_tail=[
            {
                "conversation_id": "activity:dm:SoulA",
                "role": "assistant",
                "speaker": "SoulA",
                "chat_name": "SoulA",
                "content": "I wrote a note to myself.",
                "received_at": "2026-05-08T10:00:00+00:00",
            },
            {
                "conversation_id": "sillytavern:SoulA",
                "role": "assistant",
                "speaker": "SoulA",
                "chat_name": "SoulA",
                "content": "cross hello",
                "received_at": "2026-05-08T11:00:00+00:00",
            },
        ],
        conversation_id="whatsapp:dm:contact-a",
        soul_id="SoulA",
        chat_label="[dm][Contact A]",
    )

    assert rendered.index("My Activities:") < rendered.index("My SillyTavern Conversations:")
    assert rendered.index("My Activities:") < rendered.index("My WhatsApp Conversations:")
    assert "[dm][SoulA]" in rendered
    assert "[SoulA] I wrote a note to myself." in rendered


def test_format_all_chat_history_for_ai_uses_current_chat_name_without_label() -> None:
    rendered = main._format_all_chat_history_for_ai(
        current_history=[
            {
                "role": "assistant",
                "speaker": "Siri",
                "chat_name": "Siri",
                "content": "current hello",
                "ts_ms": 1_770_000_000_000,
            }
        ],
        cross_tail=[],
        conversation_id="integrity:32bfed88-ee89-4053-81f8-3dba8b973857",
        soul_id="Siri",
    )

    assert "[dm][Siri] \u2190 current chat" in rendered
    assert "integrity:32bfed88-ee89-4053-81f8-3dba8b973857" not in rendered


def test_conversation_state_schema_preserves_pending_segment_ids(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state.db"
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, pending_segment_ids) VALUES (?, ?)",
            ("cid-current", json.dumps(["cid-current:0-1"])),
        )

        main._sqlite_ensure_conversation_state_schema(con)
        assert "undo_snapshot" in main._sqlite_table_columns(con, "conversations")
        row = main._conversation_state_row(con, "cid-current")
        state = main._conversation_state_from_row(row)

    assert state is not None
    assert state["pending_segment_ids"] == ["cid-current:0-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("force", [False, True])
async def test_run_consolidation_task_runs_pipeline_once(monkeypatch: pytest.MonkeyPatch, force) -> None:
    calls: list[int] = []
    marker = main._memorize_lock_key("UserLoop", "SoulLoop")
    monkeypatch.setattr(main, "_MEMORIZE_CANCEL", {marker})

    async def fake_pipeline_once(**_kwargs):
        assert _kwargs["running"] is main._CONSOLIDATION_RUNNING
        assert _kwargs["load_cross_tail_for_ai"] is main._load_cross_tail_for_ai
        assert _kwargs["format_all_chat_history_for_ai"] is main._format_all_chat_history_for_ai
        assert _kwargs["force"] is force
        calls.append(len(calls) + 1)
        return {"status": "ok", "result": {}}

    monkeypatch.setattr(main, "_run_consolidation_pipeline_once", fake_pipeline_once)

    out = await main._run_consolidation_task(
        object(),
        conversation_id="cid-loop",
        soul_id="SoulLoop",
        uid="UserLoop",
        force=force,
    )

    assert out == {"ok": True, "status": "ok", "result": {}}
    assert len(calls) == 1
    assert marker in main._MEMORIZE_CANCEL


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["not_due", "failure_requires_retry", "failure"])
async def test_consolidation_task_progress_does_not_report_skips_as_success(monkeypatch, outcome):
    async def pipeline(**_kwargs):
        if outcome == "failure":
            raise ValueError("Context measurement failed")
        return {"status": "skipped", "reason": outcome}

    monkeypatch.setattr(main, "_run_consolidation_pipeline_once", pipeline)
    progress = {}
    result = await main._run_consolidation_task(
        object(), conversation_id="chat", soul_id="TestSoul", uid="TestUser",
        progress_key="scope", memorize_progress=progress,
    )
    assert result["status"] == ("error" if outcome == "failure" else "skipped")
    assert progress["scope"]["active"] is False
    assert progress["scope"]["last_result"] == ("failure" if outcome == "failure" else "skipped")


@pytest.mark.asyncio
async def test_consolidation_pipeline_records_preflight_error_and_releases_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "preflight.db"
    db_path.touch()
    recorded = []
    lock = asyncio.Lock()

    def record(**kwargs):
        assert lock.locked()
        recorded.append(kwargs)

    def gather(*_args, **_kwargs):
        return {"status": "ready", "db_path": db_path}

    def fail_preflight(*_args, **_kwargs):
        raise HTTPException(status_code=500, detail="preflight failed")

    monkeypatch.setattr(consolidation, "gather_consolidation_inputs", gather)
    monkeypatch.setattr(service_factory, "_resolve_profile_if_configured", lambda *_args: "broken")
    monkeypatch.setattr(consolidation, "preflight_consolidation_profiles", fail_preflight)
    monkeypatch.setattr(
        consolidation,
        "_record_consolidation_failure",
        record,
    )
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)

    with pytest.raises(HTTPException, match="preflight failed"):
        await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn=f"sqlite:///{db_path}")),
            deps=main._make_consolidation_deps(),
            state_lock=lock,
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )

    assert recorded[0]["error"] == "500: preflight failed"
    assert ("UserOwner", "SoulOwner") not in main._CONSOLIDATION_RUNNING


@pytest.mark.asyncio
async def test_consolidation_pipeline_records_failure_and_releases_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "failure.db"
    db_path.touch()
    recorded = []
    lock = asyncio.Lock()

    def record(**kwargs):
        assert lock.locked()
        recorded.append(kwargs)

    def gather(*_args, **_kwargs):
        return {"status": "ready", "db_path": db_path, "current_chat_messages": []}

    def fail_after_gather(**_kwargs):
        raise RuntimeError("reflection failed")

    monkeypatch.setattr(service_factory, "_resolve_profile_if_configured", lambda *_args: "profile")
    monkeypatch.setattr(consolidation, "preflight_consolidation_profiles", lambda *_args: None)
    monkeypatch.setattr(consolidation, "gather_consolidation_inputs", gather)
    monkeypatch.setattr(main, "_load_cross_tail_for_ai", lambda **_kwargs: [])
    monkeypatch.setattr(main, "_format_all_chat_history_for_ai", fail_after_gather)
    monkeypatch.setattr(
        consolidation,
        "_record_consolidation_failure",
        record,
    )
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)

    with pytest.raises(RuntimeError, match="reflection failed"):
        await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn=f"sqlite:///{db_path}")),
            deps=main._make_consolidation_deps(),
            state_lock=lock,
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )

    assert recorded[0]["error"] == "reflection failed"
    assert ("UserOwner", "SoulOwner") not in main._CONSOLIDATION_RUNNING


@pytest.mark.asyncio
async def test_consolidation_pipeline_records_gather_failure_and_releases_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gather.db"
    db_path.touch()
    recorded = []
    lock = asyncio.Lock()

    def record(**kwargs):
        assert lock.locked()
        recorded.append(kwargs)

    def gather(*_args, **_kwargs):
        raise HTTPException(status_code=400, detail="segment history is damaged")

    monkeypatch.setattr(consolidation, "gather_consolidation_inputs", gather)
    monkeypatch.setattr(
        consolidation,
        "_record_consolidation_failure",
        record,
    )
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)

    with pytest.raises(HTTPException, match="segment history is damaged"):
        await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn=f"sqlite:///{db_path}")),
            deps=main._make_consolidation_deps(),
            state_lock=lock,
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )

    assert recorded[0]["error"] == "400: segment history is damaged"
    assert ("UserOwner", "SoulOwner") not in main._CONSOLIDATION_RUNNING


@pytest.mark.asyncio
async def test_consolidation_pipeline_busy_caller_cannot_release_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = ("UserOwner", "SoulOwner")
    main._CONSOLIDATION_RUNNING[key] = False
    try:
        out = await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn="sqlite:////")),
            deps=main._make_consolidation_deps(),
            state_lock=asyncio.Lock(),
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )
        assert out == {"status": "skipped", "reason": "in_progress"}
        assert key in main._CONSOLIDATION_RUNNING
        owner_progress = {"active": True, "phase": "consolidating", "current": 1, "total": 1}
        progress = {"owner": owner_progress.copy()}
        marker = main._memorize_lock_key(*key)
        monkeypatch.setattr(main, "_MEMORIZE_CANCEL", {marker})
        refused = await main._run_consolidation_task(
            object(), conversation_id="cid-owner", soul_id=key[1], uid=key[0],
            progress_key="owner", memorize_progress=progress,
        )
        assert refused == {"ok": True, "status": "skipped", "reason": "in_progress"}
        assert progress["owner"] == owner_progress
        assert marker in main._MEMORIZE_CANCEL
        assert key in main._CONSOLIDATION_RUNNING
    finally:
        main._CONSOLIDATION_RUNNING.pop(key, None)


@pytest.mark.asyncio
async def test_consolidation_pipeline_runs_once_for_concurrent_same_soul(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    lock = asyncio.Lock()

    def gather(*_args, **_kwargs):
        assert lock.locked()
        return {"status": "ready", "db_path": Path("/"), "current_chat_messages": []}

    def write(*_args, **_kwargs):
        assert lock.locked()
        return {}

    monkeypatch.setattr(
        consolidation,
        "gather_consolidation_inputs",
        gather,
    )
    monkeypatch.setattr(service_factory, "_resolve_profile_if_configured", lambda *_args: "profile")
    monkeypatch.setattr(consolidation, "preflight_consolidation_profiles", lambda *_args: None)
    monkeypatch.setattr(main, "_load_cross_tail_for_ai", lambda **_kwargs: [])
    monkeypatch.setattr(main, "_format_all_chat_history_for_ai", lambda **_kwargs: "")

    async def wait_in_prepare(*_args, **_kwargs):
        assert not lock.locked()
        entered.set()
        await release.wait()

    async def fake_llm(*_args, **_kwargs):
        assert not lock.locked()
        return {}

    monkeypatch.setattr(consolidation, "prepare_dossier_consolidation_context", wait_in_prepare)
    monkeypatch.setattr(consolidation, "run_consolidation_llm", fake_llm)
    monkeypatch.setattr(consolidation, "write_consolidation_outputs", write)

    first = asyncio.create_task(
        main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn="sqlite:////")),
            deps=main._make_consolidation_deps(),
            state_lock=lock,
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn="sqlite:////")),
            deps=main._make_consolidation_deps(),
            state_lock=lock,
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )
        assert second == {"status": "skipped", "reason": "in_progress"}
        release.set()
        assert (await first)["status"] == "ok"
    finally:
        release.set()
        if not first.done():
            first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_consolidation_pipeline_cancel_releases_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def cancel(**_kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        consolidation,
        "gather_consolidation_inputs",
        lambda *_args, **_kwargs: {"status": "ready", "db_path": Path("/"), "current_chat_messages": []},
    )
    monkeypatch.setattr(service_factory, "_resolve_profile_if_configured", lambda *_args: "profile")
    monkeypatch.setattr(consolidation, "preflight_consolidation_profiles", lambda *_args: None)
    monkeypatch.setattr(
        main,
        "_format_all_chat_history_for_ai",
        cancel,
    )

    with pytest.raises(asyncio.CancelledError):
        await main._run_consolidation_pipeline_once(
            svc=SimpleNamespace(database=SimpleNamespace(dsn="sqlite:////")),
            deps=main._make_consolidation_deps(),
            state_lock=asyncio.Lock(),
            running=main._CONSOLIDATION_RUNNING,
            load_cross_tail_for_ai=main._load_cross_tail_for_ai,
            format_all_chat_history_for_ai=main._format_all_chat_history_for_ai,
            conversation_id="cid-owner",
            soul_id="SoulOwner",
            user_id="UserOwner",
        )

    assert ("UserOwner", "SoulOwner") not in main._CONSOLIDATION_RUNNING


@pytest.mark.asyncio
async def test_force_consolidation_validation_failure_does_not_record_or_seed_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = {"user_id": "Fictional User", "soul_id": "Fictional Soul"}
    payload = {"user": scope}
    main._write_conversation_state("known-chat", **scope, updates={"digest_cursor": 0})
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: object())
    assert main._soul_activity_pause(**scope) is None
    before = main._paid_work_state(**scope)

    with pytest.raises(HTTPException, match="conversation state not found"):
        await main.force_consolidation("mistyped-conversation", payload)

    assert main._paid_work_state(**scope) == before
    assert main._soul_activity_pause(**scope) is None
    con = main._sqlite_connect(main._sqlite_current_path(**scope), mode="ro")
    try:
        assert con.execute("SELECT conversation_id FROM conversations").fetchall() == [("known-chat",)]
    finally:
        con.close()
    assert (await main.force_consolidation("known-chat", payload))["reason"] == "no_pending_segments"

    # A real pending-history failure must still pause the Soul for explicit Retry.
    main._write_conversation_state("known-chat", **scope, updates={"pending_segment_ids": ["known-chat:0-1"]})
    with pytest.raises(HTTPException, match="conversation resource not found"):
        await main.force_consolidation("known-chat", payload)
    assert main._soul_activity_pause(**scope) is not None
    assert "conversation resource not found" in main._paid_work_state(**scope)["last_consolidation_error"]


@pytest.mark.asyncio
async def test_retry_consolidation_schedules_forced_background_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    db_path = tmp_path / "Soul.db"
    db_path.touch()

    monkeypatch.setattr(
        main,
        "_consolidation_request_context",
        lambda _cid, _payload: ("cid", {}, "User", "Soul", object()),
    )
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {
                "last_consolidation_error": "RuntimeError: failed",
                "last_consolidation_error_at": datetime.now(UTC).isoformat(),
                "last_consolidation_at": None,
            },
            None,
            db_path,
        ),
    )

    marker = main._memorize_lock_key("User", "Soul")
    entered, release = asyncio.Event(), asyncio.Event()
    main._FORCED_MEMORIZE_INFLIGHT[marker] = False
    main._MEMORIZE_PROGRESS[marker] = {"active": True, "phase": "memorizing"}
    main._MEMORIZE_CANCEL.add(marker)

    async def fake_run(**kwargs):
        calls.append(kwargs)
        entered.set()
        await release.wait()
        return {"status": "ok", "result": {}}

    monkeypatch.setattr(main, "_run_consolidation_pipeline_once", fake_run)
    response = await main.retry_consolidation(
        "cid", {"user": {"user_id": "User", "soul_id": "Soul"}}
    )
    tasks = list(main._BACKGROUND_TASKS)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert response.status_code == 202
        assert calls[0]["force"] is True
        assert (await main.memorize_cancel({"user_id": "User", "soul_id": "Soul"}))["status"] == "cancel_too_late"
        release.set()
        await asyncio.gather(*tasks)
        assert marker not in main._MEMORIZE_CANCEL
        assert main._MEMORIZE_PROGRESS[marker]["active"] is False
        assert marker not in main._FORCED_MEMORIZE_INFLIGHT
        assert main._MEMORIZE_PROGRESS[marker] == {"active": False, "phase": "memorizing"}
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_retry_consolidation_rejects_running_soul(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main,
        "_consolidation_request_context",
        lambda _cid, _payload: ("cid", {}, "User", "Soul", object()),
    )
    key = ("User", "Soul")
    main._CONSOLIDATION_RUNNING[key] = False
    try:
        with pytest.raises(HTTPException, match="already in progress"):
            await main.retry_consolidation(
                "cid", {"user": {"user_id": "User", "soul_id": "Soul"}}
            )
    finally:
        main._CONSOLIDATION_RUNNING.pop(key, None)


@pytest.mark.asyncio
async def test_retry_consolidation_requires_active_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Soul.db"
    db_path.touch()
    monkeypatch.setattr(
        main,
        "_consolidation_request_context",
        lambda _cid, _payload: ("cid", {}, "User", "Soul", object()),
    )
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({}, None, db_path),
    )

    with pytest.raises(HTTPException, match="no failed consolidation"):
        await main.retry_consolidation(
            "cid", {"user": {"user_id": "User", "soul_id": "Soul"}}
        )


def test_record_consolidation_failure_never_creates_missing_soul_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "MissingSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user, _soul: missing)

    with pytest.raises(FileNotFoundError, match="soul database not found"):
        consolidation._record_consolidation_failure(
            deps=main._make_consolidation_deps(),
            soul_id="MissingSoul",
            user_id="User",
            error="RuntimeError: failed",
        )

    assert not missing.exists()


def test_record_consolidation_failure_is_soul_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Soul.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user, _soul: db_path)
    consolidation._record_consolidation_failure(
        deps=main._make_consolidation_deps(),
        soul_id="Soul",
        user_id="User",
        error="RuntimeError: invalid request",
    )
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        assert (
            main._soul_state.read(con)["last_consolidation_error"]
            == "RuntimeError: invalid request"
        )
    finally:
        con.close()

    main._write_conversation_state(
        "cid-owner",
        soul_id="Soul",
        user_id="User",
        updates={},
    )

    consolidation._record_consolidation_failure(
        deps=main._make_consolidation_deps(),
        soul_id="Soul",
        user_id="User",
        error="RuntimeError: reflection failed",
    )

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        soul = main._soul_state.read(con)
        conversation_count = con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    finally:
        con.close()
    assert soul["last_consolidation_error"] == "RuntimeError: reflection failed"
    assert conversation_count == 1

    consolidation._record_consolidation_failure(
        deps=main._make_consolidation_deps(),
        soul_id="Soul",
        user_id="User",
        error="RuntimeError: profile invalid",
    )
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        soul = main._soul_state.read(con)
    finally:
        con.close()
    assert soul["last_consolidation_error"] == "RuntimeError: profile invalid"


@pytest.mark.asyncio
async def test_turn_launch_apimw_tracks_background_task(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    runtime = {"claude_code": False, "llm_profiles": {"default": {"chat_model": "test-api"}}}

    async def fake_run_apimw(*_args: object, **_kwargs: object) -> None:
        assert _args[0]["claude_code"] is False
        assert _args[0]["llm_profiles"] == runtime["llm_profiles"]
        await release.wait()

    monkeypatch.setattr(main, "_apimw_cadence_from_cfg", lambda *_a, **_k: 1)
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_a, **_k: True)
    monkeypatch.setattr(main, "_mark_apimw_inflight", lambda *_a, **_k: True)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({"digest_cursor": -1}, None, None),
    )
    monkeypatch.setattr(main, "_run_apimw", fake_run_apimw)

    before = set(main._BACKGROUND_TASKS)
    status = main._turn_launch_apimw("cid-apimw-track", "u1", "Echo", runtime, [])

    created = set(main._BACKGROUND_TASKS) - before
    assert status == "started"
    assert len(created) == 1
    assert main._active_background_task_count() >= 1

    release.set()
    await asyncio.wait_for(asyncio.gather(*created), timeout=1)
    await asyncio.sleep(0)
    assert all(task not in main._BACKGROUND_TASKS for task in created)


def test_turn_launch_apimw_clears_inflight_when_state_load_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    cid = "cid-apimw-load-fails"
    monkeypatch.setattr(main, "_APIMW_INFLIGHT", set())

    def fail_load(*_args: object, **_kwargs: object):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(main, "_apimw_cadence_from_cfg", lambda *_a, **_k: 1)
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_a, **_k: True)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fail_load)

    assert main._turn_launch_apimw(cid, "u1", "Echo", {}, []) == "failed_to_start"
    assert not main._APIMW_INFLIGHT


@pytest.mark.asyncio
async def test_shutdown_waits_for_tracked_background_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    signals: list[int] = []

    async def slow_background() -> None:
        await release.wait()

    task = asyncio.create_task(slow_background())
    main._BACKGROUND_TASKS.add(task)
    monkeypatch.setattr(main.signal, "raise_signal", signals.append)

    shutdown_task = asyncio.create_task(main._shutdown_when_idle(max_wait_sec=1))
    await asyncio.sleep(0.05)
    assert signals == []

    release.set()
    await asyncio.wait_for(shutdown_task, timeout=2)
    await asyncio.sleep(0)
    assert signals == [main.signal.SIGINT]
    main._BACKGROUND_TASKS.discard(task)


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
async def test_cross_conversation_undo_does_not_resurrect_cache(monkeypatch, order, tmp_path):
    cache = ["p", "q", "A", "B"]
    snapshots = {
        "a": {"turn_id": "turn-a", "memory_cache": ["p", "q"], "memory_cache_entry": "A"},
        "b": {"turn_id": "turn-b", "memory_cache": ["p", "q", "A"], "memory_cache_entry": "B"},
    }
    lock = asyncio.Lock()
    monkeypatch.setattr(main, "_get_memorize_lock", lambda _key: lock)
    monkeypatch.setattr(main, "_memorize_lock_key", lambda *_args: "fictional")
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda cid, **_kwargs: ({
        "undo_snapshot": snapshots[cid], "memory_cache": list(cache), "intentions_active": [],
    }, None, tmp_path / "TestSoul.db"))
    def save(cid, **kwargs):
        cache[:] = kwargs["updates"]["memory_cache"]
        snapshots[cid] = kwargs["updates"]["undo_snapshot"]
        return {}, None
    monkeypatch.setattr(main, "_write_conversation_state", save)
    for cid in order:
        result = await main.conversation_turn_undo(cid, {
            "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "turn_id": f"turn-{cid}",
        })
        assert result["status"] == "restored"
    assert cache == ["p", "q"]
    assert snapshots == {"a": None, "b": None}


@pytest.mark.parametrize("external_id", [None, "", " ", 0, "CURRENT", " CURRENT ", "true_chat_CURRENT_me", 1, " 1 "])
def test_current_whatsapp_history_uses_configured_web_source_and_filters_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    external_id,
) -> None:
    monkeypatch.setattr(
        main,
        "_resolve_cross_source_paths",
        lambda: (tmp_path, tmp_path / ".hermes", None, tmp_path / "state.db"),
    )
    monkeypatch.setattr(
        main,
        "_resolve_whatsapp_web_source_config",
        lambda: tmp_path / "web_source.db",
    )

    captured: dict[str, Any] = {}
    source_rows = [
        {"source_message_id": source_id, "role": "user", "content": source_id}
        for source_id in (
            "before", "true_chat_CURRENT_me", "false_chat_CURRENT", "CURRENT",
            "chat_CURRENT", "chat-CURRENT", "chat:CURRENT",
            "true_CURRENT_OTHER_me", "false_chat_OTHER_CURRENT", "true_chat_CURRENT0_me",
            "prefixCURRENT", "prefix_CURRENT_tail", "10", "1", "chat_1",
        )
    ]

    def _fake_web_tail(**kwargs):
        captured.update(kwargs)
        return source_rows

    monkeypatch.setattr(main._conversation_sources, "load_whatsapp_web_source_tail", _fake_web_tail)

    rows = main._load_current_whatsapp_history_from_source(
        "whatsapp:dm:fictional@lid",
        "TestSoul",
        active_since=1780160400.0,
        external_message_id=external_id,
    )

    external = str(external_id or "").strip()
    removed = {
        "CURRENT": {"true_chat_CURRENT_me", "false_chat_CURRENT", "CURRENT", "chat_CURRENT", "chat-CURRENT", "chat:CURRENT"},
        "1": {"1", "chat_1"},
    }.get(external, {external})
    assert rows == [row for row in source_rows if row["source_message_id"] not in removed]
    assert captured["since_cursor"] == -1
    assert captured["recent_fallback_messages"] == 0
    assert captured["min_timestamp"] == 1780160400.0
    assert "max_messages" not in captured


def test_current_whatsapp_history_empty_web_source_stays_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main,
        "_resolve_cross_source_paths",
        lambda: (tmp_path, tmp_path / ".hermes", None, tmp_path / "state.db"),
    )
    monkeypatch.setattr(
        main,
        "_resolve_whatsapp_web_source_config",
        lambda: tmp_path / "web_source.db",
    )
    monkeypatch.setattr(main._conversation_sources, "load_whatsapp_web_source_tail", lambda **_kwargs: [])
    rows = main._load_current_whatsapp_history_from_source(
        "whatsapp:dm:15133278228",
        "Echo",
        active_since=None,
    )

    assert rows == []


def test_normalize_turn_history_preserves_source_speaker_and_received_at() -> None:
    rows = main._normalize_turn_history([
        {
            "role": "user",
            "speaker": "Contact A",
            "content": "hi",
            "received_at": "2026-05-30T17:00:00+00:00",
        }
    ])

    assert rows == [
        {
            "role": "user",
            "content": "hi",
            "source_message_id": "0",
            "name": "Contact A",
            "ts_ms": 1780160400000,
        }
    ]


def test_stamp_assistant_display_name_applies_only_when_missing():
    rows = [
        {"role": "assistant", "content": "a"},
        {"role": "assistant", "name": "Existing", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    main._stamp_assistant_display_name(rows, "Siri")
    assert rows[0]["name"] == "Siri"
    assert rows[0]["speaker"] == "Siri"
    assert rows[1]["name"] == "Existing"
    assert "speaker" not in rows[1]
    assert "name" not in rows[2]


def test_merge_llm_profiles_rejects_null_fields_from_client():
    defaults = {
        "default": {
            "provider": "openai",
            "api_key": "k-default",
            "base_url": "https://api.example/v1",
            "chat_model": "gpt-default",
        },
        "reflection": {
            "provider": "openai",
            "api_key": "k-default",
            "base_url": "https://api.example/v1",
            "chat_model": "gpt-reflection-default",
        },
    }
    client = {
        "default": {"api_key": None, "base_url": "https://override.example/v1"},
        "reflection": {"chat_model": "gpt-reflection-override", "api_key": None},
    }

    with pytest.raises(main.HTTPException, match="llm_profiles.default.api_key cannot be null"):
        main._merge_llm_profiles(defaults, client)


def test_merge_llm_profiles_rejects_null_profile_object():
    defaults = {
        "default": {
            "provider": "openai",
            "api_key": "k-default",
            "base_url": "https://api.example/v1",
            "chat_model": "gpt-default",
        },
    }
    client = {
        "custom": None,
    }

    with pytest.raises(main.HTTPException, match="llm_profiles.custom cannot be null"):
        main._merge_llm_profiles(defaults, client)


def test_turn_generation_metadata_uses_default_profile(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(main._CONFIG, "claude_code", False)
    service = SimpleNamespace(_claude_code=False, llm_profiles=SimpleNamespace(profiles={
        "default": SimpleNamespace(provider="nanogpt", chat_model="mistralai/mistral-small-4-119b-2603"),
    }))

    assert main._turn_generation_metadata(service) == {
        "api": "nanogpt",
        "model": "mistralai/mistral-small-4-119b-2603",
    }


def test_turn_generation_metadata_prefers_claude_code(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(main._CONFIG, "claude_code", True)
    monkeypatch.setitem(main._CONFIG, "claude_code_model", "claude-sonnet-4-6")

    assert main._turn_generation_metadata(SimpleNamespace(_claude_code=True, _claude_code_model="claude-sonnet-4-6")) == {
        "api": "claude_code",
        "model": "claude-sonnet-4-6",
    }


def test_retrieve_apimw_enabled_from_cfg_defaults_and_override():
    assert main._retrieve_apimw_enabled_from_cfg(None) is True
    assert main._retrieve_apimw_enabled_from_cfg({"retrieve": {}}) is True
    assert main._retrieve_apimw_enabled_from_cfg({"retrieve": {"apimw_enabled": True}}) is True
    assert main._retrieve_apimw_enabled_from_cfg({"retrieve": {"apimw_enabled": False}}) is False


def test_resolve_profile_if_configured_defaults_when_step_profile_missing():
    svc = SimpleNamespace(llm_profiles=SimpleNamespace(profiles={"default": {}}))
    assert main._resolve_profile_if_configured(svc, "memory_extract") is None


def test_resolve_profile_if_configured_uses_named_step_profile():
    svc = SimpleNamespace(llm_profiles=SimpleNamespace(profiles={"default": {}, "memory_extract": {}}))
    assert main._resolve_profile_if_configured(svc, "memory_extract") == "memory_extract"


@pytest.mark.parametrize("identity", [
    {"where": {"user_id": "TestOwner", "soul_id": "TestSoul"}},
    {"user": {"user_id": "TestOwner"}, "soul_id": "TestSoul"},
])
def test_run_retrieve_normalizes_identity_and_preserves_explicit_profiles(monkeypatch: pytest.MonkeyPatch, identity):
    class _FakeSvc(AnchorService):
        async def retrieve(self, *_args, **_kwargs):
            return {"items": []}

    def service(payload, **_kwargs):
        assert payload["user"] == {"user_id": "TestOwner", "soul_id": "TestSoul"}
        assert not _kwargs
        assert payload["llm_profiles"] == {"default": {"chat_model": "explicit-generic-model"}}
        assert payload["claude_code"] is False
        return _FakeSvc()

    monkeypatch.setattr(main, "_get_service_from_payload", service)
    asyncio.run(main._run_retrieve({"query": "hello", **identity,
        "llm_profiles": {"default": {"chat_model": "explicit-generic-model"}}, "claude_code": False}))


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["conversation", "direct", "turn"])
@pytest.mark.parametrize("selector", ["where", "scope", "top"])
@pytest.mark.parametrize("key", ["user_id", "soul_id"])
async def test_retrieval_rejects_conflicting_identity_before_service_access(monkeypatch, endpoint, selector, key):
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _, **_kwargs: pytest.fail("conflicting scope reached service"))
    identity = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    payload = {"query": "sketches", "message": "sketches", "user": identity}
    if selector == "top":
        payload[key] = "OtherOwner" if key == "user_id" else "OtherSoul"
    else:
        payload[selector] = {**identity, key: "OtherOwner" if key == "user_id" else "OtherSoul"}
    with pytest.raises(HTTPException, match=f"Conflicting {key}") as failure:
        if endpoint == "conversation":
            await main.conversation_retrieve("chat:fictional", payload)
        elif endpoint == "turn":
            await main.conversation_turn("chat:fictional", payload)
        else:
            await main.retrieve(payload)
    assert failure.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["shared", "direct", "mcp"])
@pytest.mark.parametrize("identity_shape", ["absent", "string", "mapping", "already", "padded"])
async def test_retrieval_anchors_cover_supplied_queries_without_mutation(monkeypatch, endpoint, identity_shape):
    anchors = {"soul": "I paint coastal sketches.", "user": "My human prefers early walks."}
    block = main._render_anchor_context(anchors)
    captured = {}

    class Service(AnchorService):
        async def retrieve(self, queries, **kwargs):
            captured.update(queries=queries, scope=kwargs["where"])
            return {"items": []}

    service = Service()
    service.anchors = anchors
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _, **_kwargs: service)
    queries = [{"role": "message", "content": {"text": "coastal sketches"}}]
    if identity_shape != "absent":
        content = {"text": "Caller identity", "tag": "preserved"} if identity_shape == "mapping" else "Caller identity"
        if identity_shape == "already":
            content += "\n\n" + block
        role = " Identity_Context " if identity_shape == "padded" else "identity_context"
        queries.insert(0, {"role": role, "content": content})
    before = json.loads(json.dumps(queries))
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    payload = {"user": scope, "queries": queries, "_read_only_retrieve": True}
    if endpoint == "shared":
        await main._run_retrieve(payload)
    elif endpoint == "direct":
        await main.retrieve(payload)
    else:
        await main.mcp_memu_retrieve(main._mcp_tools.MemuRetrieveRequest(**scope, queries=queries))
    assert queries == before
    assert captured["scope"] == scope
    result = captured["queries"]
    assert result[-1] == before[-1]
    assert [query["role"] for query in result] == [before[0]["role"] if identity_shape != "absent" else "identity_context", "message"]
    text = result[0]["content"]
    if isinstance(text, dict):
        if identity_shape == "mapping":
            assert text["tag"] == "preserved"
        text = text["text"]
    assert text.count(anchors["soul"]) == text.count(anchors["user"]) == 1
    if identity_shape != "absent":
        assert text.startswith("Caller identity")


def test_prompt_log_before_only_sets_timer(caplog: pytest.LogCaptureFixture) -> None:
    ctx = SimpleNamespace()
    request_view = SimpleNamespace(kind="chat")
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        main._prompt_log_before(ctx, request_view)
    assert hasattr(ctx, "_llm_start")
    assert caplog.text == ""


def test_prompt_log_after_emits_single_block(caplog: pytest.LogCaptureFixture) -> None:
    ctx = SimpleNamespace(
        _llm_start=0.0,
        operation="turn",
        step_id="respond",
        request_id="req-1",
        model="minimax/minimax-m2.7",
    )
    request_view = SimpleNamespace(
        kind="chat",
        metadata={"payload": {"messages": [{"role": "system", "content": "hello\nthere"}]}},
    )
    response_view = SimpleNamespace(content="ok")
    usage = SimpleNamespace(
        finish_reason="stop",
        input_tokens=1,
        output_tokens=2,
        total_tokens=3,
    )
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        main._prompt_log_after(ctx, request_view, response_view, usage)
    text = caplog.text
    assert "===== TURN · respond" in text
    assert "[PROMPT] trace=- req=req-1 op=turn step=respond model=minimax/minimax-m2.7" in text
    assert "[PAYLOAD] trace=- req=req-1 op=turn step=respond kind=chat model=minimax/minimax-m2.7" in text
    assert "[RESPONSE] trace=- req=req-1 op=turn step=respond" in text
    assert "content_chars=2" in text
    assert "[1] role: system" in text
    assert "content:\nhello\nthere" in text
    assert "hello\\nthere" not in text
    assert '\\"content\\": \\"hello' not in text
    assert "\nok\n" in text


def test_prompt_log_on_error_emits_error_block(caplog: pytest.LogCaptureFixture) -> None:
    ctx = SimpleNamespace(
        _llm_start=0.0,
        operation="retrieve",
        step_id="decide_retrieval",
        request_id="req-2",
        model="minimax/minimax-m2.7",
    )
    request_view = SimpleNamespace(
        kind="chat",
        metadata={"payload": {"messages": [{"role": "system", "content": "hello"}]}},
    )
    usage = SimpleNamespace(status="error")
    error = TimeoutError("timed out")
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        main._prompt_log_on_error(ctx, request_view, error, usage)
    text = caplog.text
    assert "===== RETRIEVE · decide_retrieval" in text
    assert "[PROMPT] trace=- req=req-2 op=retrieve step=decide_retrieval model=minimax/minimax-m2.7" in text
    assert "[PAYLOAD] trace=- req=req-2 op=retrieve step=decide_retrieval kind=chat model=minimax/minimax-m2.7" in text
    assert "[ERROR] trace=- req=req-2 op=retrieve step=decide_retrieval" in text
    assert "type=TimeoutError message=timed out" in text


@pytest.mark.parametrize("selection", [
    {}, {"user": {"user_id": "TestOwner"}}, {"scope": {"user_id": "TestOwner"}},
    {"where": {"user_id": "TestOwner"}}, {"user": {"soul_id": "TestSoul"}},
])
@pytest.mark.parametrize("request_enable", [False, True])
def test_retrieve_without_soul_scope_rejects_before_settings_or_service_access(monkeypatch, selection, request_enable):
    from fastapi.testclient import TestClient

    def unexpected_access(*_args, **_kwargs):
        pytest.fail("Unscoped retrieval must not access a database, settings or a service")

    monkeypatch.setattr(main, "_sqlite_current_path", unexpected_access)
    monkeypatch.setattr(main, "_get_service_from_payload", unexpected_access)
    monkeypatch.setattr(retrieve_orchestration, "read_soul_settings", unexpected_access)
    monkeypatch.setitem(main._CONFIG, "retrieve", {"mental_health_query": True})
    payload = {"query": "hello", **selection}
    if request_enable:
        payload["mental_health_addon"] = True
    response = TestClient(main.app).post("/retrieve", json=payload)
    assert response.status_code == 400
    assert response.json() == {"detail": "user_id and soul_id are required"}


@pytest.mark.parametrize("stored", [None, False, True])
@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("global_default", [False, True])
def test_run_retrieve_uses_soul_mental_health_preference_with_execution_opt_out(
    monkeypatch: pytest.MonkeyPatch,
    stored,
    requested,
    global_default,
):
    from fastapi.testclient import TestClient

    captured: dict[str, Any] = {}

    class _FakeSvc(AnchorService):
        async def retrieve(self, *_args, **kwargs):
            captured.update(kwargs)
            return {"items": []}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setitem(main._CONFIG, "retrieve", {"mental_health_query": global_default})
    db_path = main._sqlite_current_path("TestOwner", "TestSoul")
    settings_client = TestClient(main.app)
    if stored is not None:
        assert settings_client.patch("/souls/TestSoul/settings", json={"mental_health_addon": stored}).status_code == 200
    before = souls.read_soul_settings(db_path)
    payload = {"query": "hello", "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}}
    if requested is not None:
        payload["mental_health_addon"] = requested
    out = asyncio.run(main._run_retrieve(payload))
    assert out["method"] == "rag"
    assert captured["mental_health_enabled"] is (stored is True and requested is not False)
    assert souls.read_soul_settings(db_path) == before


@pytest.mark.asyncio
async def test_run_retrieve_settings_wait_keeps_event_loop_responsive(monkeypatch):
    from threading import Event

    entered, release, timed_out = Event(), Event(), Event()

    def held_settings_read(_path):
        entered.set()
        if not release.wait(timeout=3):
            timed_out.set()
        return {"mental_health_addon": True}

    class FakeService(AnchorService):
        async def retrieve(self, *_args, **kwargs):
            assert kwargs["mental_health_enabled"] is True
            return {"items": []}

    monkeypatch.setattr(retrieve_orchestration, "read_soul_settings", held_settings_read)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: FakeService())
    running = asyncio.create_task(main._run_retrieve({
        "query": "hello", "user": {"user_id": "TestOwner", "soul_id": "TestSoul"},
    }))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        assert not timed_out.is_set(), "The event loop must run while the settings read is waiting"
        assert not running.done()
    finally:
        release.set()
        await running


def test_run_retrieve_forwards_force_retrieve(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, Any] = {}

    class _FakeSvc(AnchorService):
        async def retrieve(self, *_args, **kwargs):
            captured.update(kwargs)
            return {"items": []}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    out = asyncio.run(
        main._run_retrieve(
            {
                "query": "hello",
                "user": {"user_id": "u", "soul_id": "s"},
                "force_retrieve": True,
            }
        )
    )
    assert out["method"] == "rag"
    assert captured["force_retrieve"] is True


@pytest.mark.asyncio
async def test_apimw_retrieve_items_sets_force_retrieve_and_item_count(monkeypatch: pytest.MonkeyPatch):
    captured_payload: dict[str, Any] = {}

    async def _fake_run_retrieve(
        payload: dict[str, Any],
        *,
        conversation_id: str | None = None,
        anchor_context: str | None = None,
    ) -> dict[str, Any]:
        captured_payload.update(payload)
        return {"result": {"items": []}}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    await main._apimw_retrieve_items(
        payload={"user": {"user_id": "u1", "soul_id": "Echo"}, "trace_id": "turn-trace"},
        focus_text="recent conversation",
        conversations_block="My WhatsApp Conversations:\n\n[dm][Marcos]\n[Marcos] hello",
        soul_id="Echo",
        history=[{"role": "user", "name": "Marcos", "content": "hello"}],
        state_row={"memory_cache": [], "intentions_active": []},
        conversation_id="cid",
        apimw_k=12,
        trace_id="apimw-trace",
    )

    assert captured_payload["force_retrieve"] is True
    assert captured_payload["query"] == "recent conversation"
    history_text = "\n".join(
        str((query.get("content") or {}).get("text") or "")
        for query in captured_payload["queries"]
        if isinstance(query, dict) and query.get("role") == "history"
    )
    assert "My WhatsApp Conversations:" in history_text
    assert "[dm][Marcos]" in history_text
    assert captured_payload["retrieve_config"]["item"]["top_k"] == 12
    assert captured_payload["trace_id"] == "apimw-trace"


@pytest.mark.asyncio
async def test_apimw_random_items_request_active_only(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, Any] = {}

    async def _fake_retrieve_items(*_args, **_kwargs):
        return {}, []

    class _Repo:
        def list_items(self, scope, *, include_superseded=False):
            captured["scope"] = scope
            captured["include_superseded"] = include_superseded
            return {key: SimpleNamespace(id=key, summary=key, memory_type=kind, extra=extra,
                                         happened_at=None, created_at=None)
                    for key, kind, extra in [
                        ("archived", "subconscious", {"apimw_subconscious_insight": True}),
                        ("ordinary", "subconscious", {}), ("evidence", "knowledge", {}),
                    ]}

    monkeypatch.setattr(main, "_apimw_retrieve_items", _fake_retrieve_items)
    svc = SimpleNamespace(database=SimpleNamespace(
        memory_item_repo=_Repo(), triple_repo=SimpleNamespace(resolved_memory_edges=lambda *_args: []),
    ))

    result = await main._apimw_collect_memory_items(
        svc,
        payload={"user": {"user_id": "u1", "soul_id": "Echo"}},
        focus_text="recent conversation",
        conversations_block="My WhatsApp Conversations:\n\n[dm][Fictional Owner]\n[Fictional Owner] hello",
        history=[],
        state_row={"memory_cache": [], "intentions_active": []},
        conversation_id="cid",
        soul_id="Echo",
        apimw_k=20,
        apimw_random_count=5,
        scope={"user_id": "u1", "soul_id": "Echo"},
        trace_id="apimw-trace",
    )

    assert captured == {
        "scope": {"user_id": "u1", "soul_id": "Echo"},
        "include_superseded": False,
    }
    assert {item["id"] for item in result} == {"ordinary", "evidence"}


def test_run_retrieve_rejects_non_boolean_force_retrieve(monkeypatch: pytest.MonkeyPatch):
    class _FakeSvc(AnchorService):
        async def retrieve(self, *_args, **_kwargs):
            return {"items": []}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())

    with pytest.raises(main.HTTPException, match="'force_retrieve' must be a boolean"):
        asyncio.run(
            main._run_retrieve(
                {
                    "query": "hello",
                    "user": {"user_id": "u", "soul_id": "s"},
                    "force_retrieve": "true",
                }
            )
        )


def test_estimate_unmemorized_tokens_respects_digest_cursor():
    messages = [
        {"content": "one two three"},
        {"content": "four five six"},
        {"content": "seven eight nine"},
    ]
    full_tokens = main._estimate_unmemorized_tokens(messages, -1)
    tail_tokens = main._estimate_unmemorized_tokens(messages, 1)
    assert full_tokens > tail_tokens > 0
    assert tail_tokens == main._estimate_unmemorized_tokens(messages[2:], -1)
    assert main._estimate_unmemorized_tokens(messages, 99) == 0


def test_split_indices_by_sleep_keeps_all_qualifying_boundaries():
    def _ts(y: int, m: int, d: int, hh: int, mm: int = 0) -> int:
        return int(datetime(y, m, d, hh, mm, tzinfo=UTC).timestamp() * 1000)

    messages = [
        {"ts_ms": _ts(2026, 1, 1, 21, 0)},
        {"ts_ms": _ts(2026, 1, 2, 9, 0)},
        {"ts_ms": _ts(2026, 1, 2, 21, 0)},
        {"ts_ms": _ts(2026, 1, 3, 9, 0)},
        {"ts_ms": _ts(2026, 1, 3, 21, 0)},
        {"ts_ms": _ts(2026, 1, 4, 9, 0)},
    ]
    splits, stats = main._split_indices_by_sleep(
        messages,
        UTC,
        3 * 60 * 60,
    )

    assert splits == [1, 3, 5]
    assert stats["nights_qual"] == 3


def test_turn_launch_apimw_uses_global_turn_cadence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    monkeypatch.setattr(main, "_apimw_cadence_from_cfg", lambda *_a, **_k: 3)
    monkeypatch.setattr(main, "_mark_apimw_inflight", lambda *_a, **_k: False)
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)

    for cid in ("cid-1", "cid-2"):
        assert main._turn_launch_apimw(cid, "u1", "Echo", {}, []) == "skipped_cadence"

    status_three = main._turn_launch_apimw(
        "cid-3",
        "u1",
        "Echo",
        {},
        [],
    )
    assert status_three == "skipped_inflight"


@pytest.mark.asyncio
async def test_turn_launch_apimw_passes_floored_history_after_memorize(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(main, "_apimw_cadence_from_cfg", lambda *_a, **_k: 1)
    monkeypatch.setattr(main, "_mark_apimw_inflight", lambda *_a, **_k: True)
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: tmp_path / "state.db")
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({**_retrieve_state_row(), "digest_cursor": 8, "last_memorize_at": "2026-05-01T00:00:00+00:00"}, None, None),
    )

    captured: dict[str, object] = {}

    async def _fake_run_apimw(*_args: object, **kwargs: object) -> None:
        captured["current_history"] = kwargs.get("current_history")

    monkeypatch.setattr(main, "_run_apimw", _fake_run_apimw)

    history = [
        {"role": "assistant", "content": f"msg_{idx}", "source_conversation_index": idx}
        for idx in range(10)
    ]
    status = main._turn_launch_apimw("cid", "u1", "Echo", {}, history)
    await asyncio.sleep(0)

    assert status == "started"
    assert [row["content"] for row in captured.get("current_history") or []] == [f"msg_{idx}" for idx in range(2, 10)]



def test_normalize_conversation_uses_created_at_when_timestamp_missing():
    conv = [{"role": "user", "content": "hello", "created_at": "2026-04-16T12:00:00Z"}]
    out = main._normalize_conversation(conv)

    assert isinstance(out, list) and out
    assert out[0]["ts_ms"] == int(datetime(2026, 4, 16, 12, 0, tzinfo=UTC).timestamp() * 1000)


def test_normalize_conversation_uses_received_at_when_timestamp_missing():
    conv = [{"role": "user", "content": "hello", "received_at": "2026-04-16T12:00:00Z"}]
    out = main._normalize_conversation(conv)

    assert isinstance(out, list) and out
    assert out[0]["ts_ms"] == int(datetime(2026, 4, 16, 12, 0, tzinfo=UTC).timestamp() * 1000)
    assert out[0]["received_at"] == "2026-04-16T12:00:00Z"


def test_normalized_day_only_timestamp_reaches_memu_without_day_shift():
    out = main._normalize_conversation(
        [{"role": "user", "content": "fictional day", "received_at": "2026-01-02"}]
    )

    assert grouped_chat_happened_at(out[0]) == datetime(2026, 1, 2)


def test_normalize_conversation_preserves_cross_memorize_metadata():
    conv = [
        {
            "role": "user",
            "name": "Marcos",
            "content": "hello",
            "source_label": "whatsapp:group",
            "source_conversation_id": "whatsapp:group:123@g.us",
            "source_conversation_index": 42,
            "received_at": "2026-05-15T12:00:00+00:00",
            "memorize_chat": False,
        }
    ]
    out = main._normalize_conversation(conv)
    assert isinstance(out, list) and out
    assert out[0]["source_label"] == "whatsapp:group"
    assert out[0]["source_conversation_id"] == "whatsapp:group:123@g.us"
    assert out[0]["source_conversation_index"] == 42
    assert out[0]["received_at"] == "2026-05-15T12:00:00+00:00"
    assert out[0]["memorize_chat"] is False


def test_normalize_conversation_preserves_chat_name_for_rendering():
    conv = [
        {
            "role": "user",
            "name": "Marcos",
            "chat_name": "Siri",
            "content": "hello",
        }
    ]
    out = main._normalize_conversation(conv)
    assert isinstance(out, list) and out
    assert out[0]["chat_name"] == "Siri"


def test_stamp_current_conversation_metadata_adds_render_labels():
    rows = [
        {"role": "user", "name": "Marcos", "content": "hello"},
        {
            "role": "user",
            "name": "Liz",
            "content": "cross",
            "source_conversation_id": "whatsapp:dm:447879696252",
            "chat_name": "Contact B",
        },
    ]
    main._memorize_endpoint.stamp_current_conversation_metadata(
        rows,
        conversation_id="integrity:32bfed88-ee89-4053-81f8-3dba8b973857",
        chat_name="Siri",
    )
    assert rows[0]["source_conversation_id"] == "integrity:32bfed88-ee89-4053-81f8-3dba8b973857"
    assert rows[0]["chat_name"] == "Siri"
    assert rows[1]["source_conversation_id"] == "whatsapp:dm:447879696252"
    assert rows[1]["chat_name"] == "Contact B"


def test_build_cross_conversation_payload_uses_channels_memorize_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _background_whatsapp_policy("123")
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    out = main._build_cross_conversation_payload(
        "whatsapp:dm:123",
        "u1",
        "Echo",
        {"claude_code": False, "llm_profiles": {"default": {"chat_model": "test-api"}}},
        [{"role": "user", "content": "hello"}],
        -1,
        False,
    )
    assert isinstance(out, dict)
    assert out["claude_code"] is False
    assert out["llm_profiles"]["default"]["chat_model"] == "test-api"
    conversation = out.get("conversation")
    assert isinstance(conversation, list) and conversation
    assert conversation[0].get("memorize_chat") is False


def test_build_cross_conversation_payload_request_flag_overrides_state_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    out = main._build_cross_conversation_payload(
        "whatsapp:dm:123",
        "u1",
        "Echo",
        {"memorize_chat": True, "chat_name": "Contact B"},
        [{"role": "user", "content": "hello"}],
        -1,
        False,
    )
    assert isinstance(out, dict)
    conversation = out.get("conversation")
    assert isinstance(conversation, list) and conversation
    assert conversation[0].get("memorize_chat") is True
    assert conversation[0].get("chat_name") == "Contact B"


@pytest.mark.asyncio
async def test_build_cross_conversation_payload_includes_background_rolling_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, rolling_summary) VALUES (?, ?, ?)",
            ("bg-chat", 0, "rolled summary"),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, rolling_summary) VALUES (?, ?, ?)",
            ("mentra:stale", 0, "must not become a background summary"),
        )
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    out = main._build_cross_conversation_payload(
        "replika:quiet-summary-trigger",
        "u1",
        "Echo",
        {"memorize_chat": True},
        [{"role": "user", "content": "hello"}],
        -1,
        True,
    )
    assert isinstance(out, dict)
    rs = out.get("_background_rolling_summaries")
    assert isinstance(rs, dict)
    assert rs.get("bg-chat", {}).get("summary") == "rolled summary"
    assert "mentra:stale" not in rs
    assert "bg-chat" not in out["_final_cursors"]
    assert main._prepare_frozen_memorize(out, "u1", "Echo")
    assert out["_background_rolling_summaries"] == rs
    captured = []

    class QuietService(SavedBatchService):
        async def extract(self, **kwargs):
            captured.extend(kwargs["segments"])
            failure = main._paid_work_state("u1", "Echo")["memorize_failure"]
            assert failure["filing_policy"]["bg-chat"] is False
            assert "bg-chat" not in failure["targets"]
            return [{}]

    service = QuietService()
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    from unittest.mock import AsyncMock
    monkeypatch.setattr(main, "_run_consolidation_task", AsyncMock(return_value={"status": "skipped"}))
    try:
        assert await main._run_memorize_segments(
            memorize_segments=[("unused", out["conversation"], 0, 0, (0, 0))],
            svc=service, scope={"user_id": "u1", "soul_id": "Echo"},
            conversation_id=out["conversation_id"], soul_id="Echo", uid="u1",
            processed_cursor=-1, safe=out, resource_url="unused", chat_key=None,
            merged_len=1, force=True, sleep_stats=None, segments_dir=segments_dir,
            cross_memorize=True, final_cursors=out["_final_cursors"],
        )
        rows = captured[0]["segment"]["segment_background_context_rows"]
        assert any(row["source_conversation_id"] == "bg-chat" and row["summary"] == "rolled summary" for row in rows)
        with main._sqlite_connect(db_path) as con:
            assert con.execute("SELECT rolling_summary, rolling_summary_cursor_id FROM conversations WHERE conversation_id = 'bg-chat'").fetchone() == ("rolled summary", None)
    finally:
        if hasattr(service, "engine"):
            service.database.close()


@pytest.mark.parametrize("targets,complete", [
    ({}, False),
    ({"replika:background": {"cursor": 99, "memory_producing": False}}, True),
    ({"replika:primary": {"cursor": 2}}, False),
    ({"replika:primary": {"cursor": 1}, "replika:background": {"cursor": 99, "memory_producing": False}}, True),
])
def test_memorize_completion_distinguishes_empty_and_supporting_targets(targets, complete):
    main._write_conversation_state("replika:primary", user_id="TestOwner", soul_id="TestSoul",
        updates={"digest_cursor": 1, "last_memorize_at": datetime.now(UTC).isoformat()})
    assert main._memorize_targets_complete("TestOwner", "TestSoul", targets) is complete


def test_frozen_background_capture_survives_queued_rollup_advancement(monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    primary, background = "replika:primary", "whatsapp:dm:test-background"
    main._write_conversation_state(primary, **scope, updates={})
    main._write_conversation_state(background, **scope, updates={
        "memorize_chat": False, "rolling_summary": "NEW rolling summary", "rolling_summary_cursor_id": 999,
        "rolling_summary_cursor_source_message_id": "new-rollup-id", "rolling_summary_cursor_ts": 200})
    captured = {"role": "unknown", "content": "Captured before rollup", "memorize_chat": False,
        "source_conversation_id": background, "source_message_id": "captured-id", "source_conversation_index": 4}
    bound = {"cursor": 4, "source_message_id": "captured-id", "ts": 100, "memory_producing": False}
    prior = {background: {"summary": "OLD rolling summary", "source_conversation_id": background}}
    safe = {"conversation_id": primary, "conversation": [
        {"role": "user", "content": "Primary work", "source_conversation_id": primary,
         "source_conversation_index": 0, "memorize_chat": True}, captured],
        "_final_cursors": {primary: {"cursor": 0, "memory_producing": True}, background: bound},
        "_background_rolling_summaries": prior}
    monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda *_a: pytest.fail("Background capture must not rebase"))
    assert main._prepare_frozen_memorize(safe, scope["user_id"], scope["soul_id"])
    assert captured in safe["conversation"] and captured["source_conversation_index"] == 4
    assert safe["_final_cursors"][background] == bound
    assert safe["_background_rolling_summaries"] == prior


@pytest.mark.parametrize("anchor", ["replika:primary", "replika:tail"])
def test_retry_reconstructs_quiet_and_tail_context_under_captured_policy(monkeypatch, anchor):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    for cid in ("replika:primary", "replika:quiet", "replika:tail"):
        main._write_conversation_state(cid, **scope, updates={
            "memorize_chat": True, "digest_cursor": 9, "last_memorize_at": datetime.now(UTC).isoformat(),
            "rolling_summary_cursor_id": 2, "rolling_summary": "Captured context " + cid,
        })
    seen = []
    def source(**kwargs):
        seen.append((kwargs["conversation_id"], kwargs["since_cursor"]))
        return [{"role": "user", "content": "Fictional new message", "source_conversation_index": 10,
                 "received_at": "2026-01-01T00:00:00+00:00"}]
    def background(**kwargs):
        seen.append((kwargs["conversation_id"], kwargs["rolling_summary_cursor_id"]))
        return [] if kwargs["conversation_id"] == "replika:quiet" else source(
            conversation_id=kwargs["conversation_id"], since_cursor=kwargs["rolling_summary_cursor_id"])
    monkeypatch.setattr(main, "_load_tail_for_source_conversation", source)
    monkeypatch.setattr(main, "_load_background_rollup_tail", background)
    failure = {"conversation_id": anchor, "targets": {"replika:primary": {"cursor": 10}},
               "filing_policy": {"replika:primary": True, "replika:quiet": False, "replika:tail": False}}
    result = main._saved_memorize_payload(anchor, **scope, failure=failure)
    assert ("replika:tail", 9) in seen
    assert ("replika:tail", 2) not in seen
    assert result["_background_rolling_summaries"]["replika:quiet"]["summary"] == "Captured context replika:quiet"
    assert result["_background_rolling_summaries"]["replika:tail"]["summary"] == "Captured context replika:tail"
    assert any(row["source_conversation_id"] == "replika:tail" and row["memorize_chat"] is False for row in result["conversation"])


@pytest.mark.parametrize("live,captured,change_during_read", [
    (True, None, False), (False, None, False), (False, True, False), (True, False, False), (None, None, False),
    (True, None, True), (False, None, True),
])
def test_retry_anchor_uses_one_policy_for_cursor_and_filing(tmp_path, monkeypatch, live, captured, change_during_read):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "whatsapp:dm:19990000001"
    main._write_conversation_state(cid, **scope, updates={
        "memorize_chat": not bool(live), "digest_cursor": 0,
        "last_memorize_at": "2026-01-01T00:00:00+00:00",
        "rolling_summary_cursor_id": 2, "rolling_summary": "Earlier background context",
    })
    (tmp_path / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
        "19990000001@s.whatsapp.net": {"policy": "excluded" if live is None else "full", "memorize": bool(live)},
    }}}))
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, tmp_path, None, None))
    expected = live if captured is None else captured
    seen = []

    def source(**kwargs):
        assert expected is not None, "Excluded anchor must not read its source"
        seen.append(kwargs["since_cursor"])
        if change_during_read:
            (tmp_path / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
                "19990000001@s.whatsapp.net": {"policy": "full", "memorize": not live},
            }}}))
        return [{"role": "user", "content": f"Fictional row {index}", "source_message_id": f"id-{index}",
                 "source_conversation_index": index, "received_at": "2026-01-01T12:00:00+00:00"}
                for index in range(1, 4) if index > kwargs["since_cursor"]]

    monkeypatch.setattr(main, "_load_tail_for_source_conversation", source)
    built = []
    builder = main._build_cross_conversation_payload
    def build(*args, **kwargs):
        payload = builder(*args, **kwargs)
        built.append(payload)
        return payload
    monkeypatch.setattr(main, "_build_cross_conversation_payload", build)
    failure = {"targets": {}, "filing_policy": {} if captured is None else {cid: captured}}
    result = main._saved_memorize_payload(cid, **scope, failure=failure)
    if expected is None:
        assert result is None and seen == []
    else:
        assert seen == [0 if expected else 2]
        assert (result is None) is (not expected)
        assert [row["source_conversation_index"] for row in built[0]["conversation"]] == ([1, 2, 3] if expected else [3])
        assert all(row["memorize_chat"] is expected for row in built[0]["conversation"])


def test_build_cross_conversation_payload_preserves_background_cursor_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _background_whatsapp_policy("bg-chat")
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        now_iso = datetime.now(UTC).isoformat()
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("trigger", 1, -1, None, now_iso),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, rolling_summary_cursor_id, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("whatsapp:dm:bg-chat", 0, 10, now_iso),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    monkeypatch.setattr(
        main._conversation_sources,
        "load_whatsapp_web_source_tail_after_rowid",
        lambda **_kwargs: [
            {
                "id": 11,
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": "new",
                "source_message_id": "msg-11",
                "ts_ms": 1_000,
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-01T00:01:00+00:00",
                "conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_index": 11,
            }
        ],
    )
    out = main._build_cross_conversation_payload(
        "trigger",
        "u1",
        "Echo",
        {"memorize_chat": True},
        [{"role": "user", "content": "hello"}],
        -1,
        True,
    )
    assert isinstance(out, dict)
    rows = [
        row for row in list(out.get("conversation") or [])
        if str(row.get("source_conversation_id") or "") == "whatsapp:dm:bg-chat"
    ]
    assert len(rows) == 1
    assert rows[0]["content"] == "new"
    assert rows[0]["memorize_chat"] is False
    assert out["_final_cursors"]["whatsapp:dm:bg-chat"]["cursor"] == rows[0]["source_conversation_index"]
    assert out["_final_cursors"]["whatsapp:dm:bg-chat"]["memory_producing"] is False


def test_source_cursor_checkpoint_uses_highest_web_source_rowid() -> None:
    checkpoint = main._source_cursor_checkpoint(
        [
            {
                "source_conversation_index": 17,
                "source_message_id": "message-17",
                "ts_ms": 17_000,
            },
            {
                "source_conversation_index": 9,
                "source_message_id": "message-9",
                "ts_ms": 9_000,
            },
        ],
        web_source=True,
    )

    assert checkpoint == {
        "cursor": 17,
        "source_message_id": "message-17",
        "ts": 17,
    }


def test_build_cross_conversation_payload_isolates_cross_source_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        now_iso = datetime.now(UTC).isoformat()
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("trigger", 1, -1, None, now_iso),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("bg-good", 1, -1, None, now_iso),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("bg-bad", 1, -1, None, now_iso),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))

    def _fake_tail_loader(**kwargs):
        cid = str(kwargs.get("conversation_id") or "")
        if cid == "bg-bad":
            raise RuntimeError("source missing")
        if cid == "bg-good":
            return [
                {
                    "role": "user",
                    "speaker": "Marcos",
                    "chat_name": "Marcos",
                    "content": "hello from good",
                    "source_label": "whatsapp:dm",
                    "received_at": "2026-05-01T00:01:00+00:00",
                    "conversation_id": "bg-good",
                    "source_conversation_id": "bg-good",
                    "source_conversation_index": 0,
                }
            ]
        return []

    monkeypatch.setattr(main, "_load_tail_for_source_conversation", _fake_tail_loader)

    out = main._build_cross_conversation_payload(
        "trigger",
        "u1",
        "Echo",
        {"memorize_chat": True},
        [{"role": "user", "content": "hello from trigger"}],
        -1,
        True,
    )
    assert isinstance(out, dict)
    rows = [
        row for row in list(out.get("conversation") or [])
        if str(row.get("source_conversation_id") or "") == "bg-good"
    ]
    assert len(rows) == 1
    assert rows[0]["content"] == "hello from good"


def test_load_tail_for_source_conversation_uses_web_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    channels_home = tmp_path / "channels"
    channels_home.mkdir()
    (channels_home / "config.json").write_text(
        "invalid legacy prefix config must not be read"
    )
    monkeypatch.setitem(
        main._CONFIG,
        "hermes",
        {
            "home": str(channels_home),
            "whatsapp_web_source_db": str(tmp_path / "web_source.db"),
        },
    )
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)

    def _fake_web_tail(**kwargs):
        captured.update(kwargs)
        return [
            {
                "role": "assistant",
                "speaker": "Siri",
                "content": "from web source",
                "source_conversation_index": 12,
            }
        ]

    monkeypatch.setattr(main._conversation_sources, "load_whatsapp_web_source_tail", _fake_web_tail)

    rows = main._load_tail_for_source_conversation(
        conversation_id="whatsapp:dm:15133278228",
        user_id="u1",
        soul_id="Siri",
        since_cursor=10,
        recent_fallback_messages=0,
        storage_dir=tmp_path,
        hermes_home_path=tmp_path / ".hermes",
        sessions_index_path=None,
        state_db_path=None,
    )

    assert rows[0]["content"] == "from web source"
    assert captured["since_cursor"] == 10
    assert captured["soul_id"] == "Siri"
    assert "reply_prefix" not in captured
    assert captured["min_timestamp"] == 100.0


@pytest.mark.parametrize("mic_source,label", [("phone", "Phone"), ("glasses", "Smartglasses"), (None, "Iris")])
@pytest.mark.parametrize("question_time,reply_time", [
    ("00:59:00", "01:00:00"), ("01:01:00", "01:00:00"), ("01:00:00", "01:00:00"),
])
def test_mentra_bootstrap_does_not_mark_a_previous_sitting_as_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mic_source: str | None,
    label: str,
    question_time: str,
    reply_time: str,
) -> None:
    mentra_storage = tmp_path / "mentra"
    monkeypatch.setattr(conversation_sources, "mentra_storage_dir", lambda: mentra_storage)
    db_path = tmp_path / "Codexia.db"
    main._souls.publish_soul_db(db_path, "Fictional User")
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations "
            "(conversation_id, user_id, soul_id, digest_cursor, last_memorize_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                "mentra:test-device",
                "Fictional User",
                "Codexia",
                1,
                "2026-08-23T02:00:00Z",
            ),
        )
        con.commit()
    finally:
        con.close()
    conversation_sources.persist_mentra_history_snapshot(
        storage_dir=mentra_storage,
        user_id="Fictional User",
        soul_id="Codexia",
        conversation_id="mentra:test-device",
        history=[{
            "event_id": "fictional-sitting:1",
            "sequence": 1,
            "event_kind": "transcript",
            "role": "user",
            "content": "A prior fictional question.",
            "mic_source": mic_source,
            "transcript_status": "complete",
            "received_at": f"2026-08-23T{question_time}+00:00",
        }, {
            "event_id": "fictional-sitting:2",
            "sequence": 2,
            "event_kind": "transcript",
            "role": "assistant",
            "content": "A prior fictional reply.",
            "transcript_status": "complete",
            "received_at": f"2026-08-23T{reply_time}+00:00",
        }],
    )
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    monkeypatch.setattr(main, "_get_storage_dir", lambda _config: tmp_path)
    monkeypatch.setattr(main, "_load_activity_tail_for_ai", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(main, "_load_cross_tail_from_sources", lambda *_args, **_kwargs: [])

    rendered = main._load_mentra_cross_chat_context(
        user_id="Fictional User",
        soul_id="Codexia",
        conversation_id="mentra:test-device",
    )

    assert "My Video Conversations:" in rendered
    assert f"[dm][{label}]" in rendered
    assert "current chat" not in rendered
    assert "[Codexia] A prior fictional reply." in rendered
    assert rendered.index("A prior fictional question.") < rendered.index("A prior fictional reply.")


def test_recovery_start_reaches_the_real_bootstrap_context_before_token_mint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    scope = {"user_id": "Fictional User", "soul_id": "Quill"}
    cid = conversation_sources.MENTRA_CONVERSATION_ID
    storage = tmp_path / "mentra"
    db_path = tmp_path / "Quill.db"
    main._souls.publish_soul_db(db_path, scope["user_id"])
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    monkeypatch.setattr(conversation_sources, "mentra_storage_dir", lambda: storage)
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    monkeypatch.setattr(main, "_CONSOLIDATION_RUNNING", {})
    monkeypatch.setattr(main._mentra_routes, "_leases", {})
    monkeypatch.setattr(main._mentra_routes, "_start_claims", {})
    monkeypatch.setitem(main._CONFIG, "mentra", {"gemini_api_key": "fictional-key",
        "model": "fictional-model", "voice": "fictional-voice"})

    # The registered route and real source reader must both use disposable storage.
    write = conversation_sources._write_chat_snapshot

    def write_snapshot(path, data):
        assert path.is_relative_to(tmp_path)
        return write(path, data)

    monkeypatch.setattr(conversation_sources, "_write_chat_snapshot", write_snapshot)

    async def anchors(_scope):
        return {"soul": SimpleNamespace(summary="I am Quill.", description="soul"),
                "user": SimpleNamespace(summary="My human enjoys fictional coastlines.", description="user")}

    service = SimpleNamespace(ensure_dossier_anchors=anchors, build_dossier_index=lambda _scope: "- Fictional Places")
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_args, **_kwargs: service)
    prompts = []

    async def mint(**kwargs):
        prompts.append(kwargs["system_instruction"])
        return "fictional-token"

    monkeypatch.setattr(main._mentra_routes, "_mint_gemini_token", mint)
    content = "The fictional lighthouse glowed amber."
    body = {**scope, "device_session_id": "fictional-phone", "mode": "continuous",
        "photo_work_protocol": "iris-photo-work-v2", "recovery": {"sitting_id": "old-sitting", "events": [
            {"event_id": "old-sitting:1", "sequence": 1, "event_kind": "transcript", "role": "user",
             "content": content, "status": "interrupted", "mic_source": "phone"},
        ]}}
    client = TestClient(main.app)
    try:
        response = client.post("/integration/mentra/session/start", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["recovery"] == {"sitting_id": "old-sitting", "ack_sequence": 1}
        assert response.json()["next_transcript_sequence"] == 2
        assert len(prompts) == 1 and content in prompts[0]
        assert "My Video Conversations:" in prompts[0] and "[dm][Phone]" in prompts[0]
        assert "current chat" not in prompts[0]
        saved = conversation_sources.load_mentra_history_snapshot(storage_dir=storage,
            **scope, conversation_id=cid)
        assert saved[0]["event_id"] == "old-sitting:1"
        state, _, _ = main._load_turn_state_and_soul_card(cid, **scope)
        assert state["memorize_chat"] is True
    finally:
        main._mentra_routes._leases.clear()
        main._mentra_routes._start_claims.clear()


def test_cross_payload_preserves_projected_mentra_sequence_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    projected = [
        {
            "role": "user",
            "content": "Fictional retained line.",
            "source_conversation_index": 500,
            "received_at": "2026-08-23T08:00:00Z",
        },
        {
            "role": "assistant",
            "content": "Fictional retained reply.",
            "source_conversation_index": 501,
            "received_at": "2026-08-23T12:00:00Z",
        },
    ]

    payload = main._build_cross_conversation_payload(
        "mentra:test-device",
        "u1",
        "Echo",
        {"memorize_chat": True},
        projected,
        499,
    )

    assert payload is not None
    trigger_rows = [
        row
        for row in payload["conversation"]
        if row["source_conversation_id"] == "mentra:test-device"
    ]
    assert [row["source_conversation_index"] for row in trigger_rows] == [500, 501]
    assert payload["_final_cursors"]["mentra:test-device"]["cursor"] == 501


def test_cross_memorize_keeps_mentra_full_memory_when_state_is_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con = main._sqlite_connect(tmp_path / "Echo.db")
    con.row_factory = sqlite3.Row
    main._sqlite_ensure_conversation_state_schema(con)
    con.execute(
        "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor) VALUES (?, ?, ?)",
        ("mentra:test-device", 0, -1),
    )
    con.commit()
    monkeypatch.setattr(main, "_load_tail_for_source_conversation", lambda **_kwargs: [{"content": "Fictional line."}])
    try:
        tails = main._cross_history._load_cross_memorize_tails_from_sources(
            con,
            user_id="u1",
            soul_id="Echo",
        )
    finally:
        con.close()

    assert tails["mentra:test-device"][0]["memorize_chat"] is True


def test_load_tail_for_source_conversation_dispatches_mentra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mentra_storage = tmp_path / "mentra"
    monkeypatch.setattr(main._conversation_sources, "mentra_storage_dir", lambda: mentra_storage)
    captured: dict[str, Any] = {}

    def load_mentra(**kwargs: Any) -> list[dict[str, Any]]:
        captured.update(kwargs)
        return [{"content": "Fictional smartglasses tail."}]

    monkeypatch.setattr(main._conversation_sources, "load_mentra_tail", load_mentra)

    rows = main._load_tail_for_source_conversation(
        conversation_id="mentra:test-device",
        user_id="Fictional User",
        soul_id="Codexia",
        since_cursor=4,
        recent_fallback_messages=8,
        storage_dir=tmp_path,
        hermes_home_path=None,
        sessions_index_path=None,
        state_db_path=None,
    )

    assert rows == [{"content": "Fictional smartglasses tail."}]
    assert captured["storage_dir"] == mentra_storage
    assert captured["since_cursor"] == 4
    assert captured["conversation_id"] == "mentra:test-device"


def test_load_background_rollup_tail_uses_assistant_source_ids_for_web_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main,
        "_resolve_cross_source_paths",
        lambda: (tmp_path, tmp_path / ".hermes", tmp_path / "sessions.json", tmp_path / "state.db"),
    )
    monkeypatch.setattr(
        main,
        "_resolve_whatsapp_web_source_config",
        lambda: tmp_path / "web_source.db",
    )
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(
        main._conversation_sources,
        "load_whatsapp_assistant_source_speakers",
        lambda **_kwargs: {"ASSISTANT-ID": "Beacon"},
    )
    captured: dict[str, Any] = {}

    def _fake_tail(**kwargs):
        captured.update(kwargs)
        return [
            {
                "role": "assistant",
                "content": "reply",
                "source_conversation_index": 11,
            }
        ]

    monkeypatch.setattr(main._conversation_sources, "load_whatsapp_web_source_tail_after_rowid", _fake_tail)

    rows = main._load_background_rollup_tail(
        conversation_id="whatsapp:dm:bg-chat",
        user_id="u1",
        soul_id="Echo",
        rolling_summary_cursor_id=10,
    )

    assert rows[0]["speaker"] == "Echo"
    assert captured["assistant_source_speakers"] == {"ASSISTANT-ID": "Beacon"}
    assert captured["after_rowid"] == 10
    assert captured["min_timestamp"] == 100.0


def test_build_cross_conversation_payload_does_not_advance_cursor_for_parent_only_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        now_iso = datetime.now(UTC).isoformat()
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("trigger", 1, -1, None, now_iso),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("whatsapp:dm:bg-chat", 1, -1, None, now_iso),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(
        main,
        "_load_tail_for_source_conversation",
        lambda **kwargs: [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": "parent only",
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-01T00:01:00+00:00",
                "conversation_id": kwargs["conversation_id"],
                "source_conversation_id": kwargs["conversation_id"],
                "source_conversation_index": -1,
            }
        ]
        if kwargs["conversation_id"] == "whatsapp:dm:bg-chat"
        else [],
    )

    out = main._build_cross_conversation_payload(
        "trigger",
        "u1",
        "Echo",
        {"memorize_chat": True},
        [{"role": "user", "content": "hello from trigger"}],
        -1,
        True,
    )
    assert isinstance(out, dict)
    assert "whatsapp:dm:bg-chat" not in out["_final_cursors"]


@pytest.mark.asyncio
async def test_build_cross_conversation_payload_keeps_background_tail_without_rollup_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _background_whatsapp_policy("bg-chat")
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        now_iso = datetime.now(UTC).isoformat()
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, digest_cursor, last_memorize_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("trigger", 1, -1, None, now_iso),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, memorize_chat, rolling_summary_cursor_id, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("whatsapp:dm:bg-chat", 0, 10, now_iso),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)
    monkeypatch.setattr(
        main._conversation_sources,
        "load_whatsapp_web_source_tail_after_rowid",
        lambda **_kwargs: [
            {
                "id": 11,
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": "new one",
                "source_message_id": "msg-11",
                "ts_ms": 1_000,
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-01T00:01:00+00:00",
                "conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_index": 11,
            },
            {
                "id": 12,
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": "new two",
                "source_message_id": "msg-12",
                "ts_ms": 2_000,
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-01T04:01:00+00:00",
                "conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_id": "whatsapp:dm:bg-chat",
                "source_conversation_index": 12,
            },
        ],
    )
    queued: list[dict[str, Any]] = []
    monkeypatch.setattr(
        main,
        "_queue_background_rollup_task",
        lambda **kwargs: queued.append(kwargs),
    )

    out = main._build_cross_conversation_payload(
        "trigger",
        "u1",
        "Echo",
        {"memorize_chat": True},
        [{"role": "user", "content": "hello"}],
        -1,
        True,
    )
    assert isinstance(out, dict)
    assert queued == []
    conversation = out.get("conversation")
    assert isinstance(conversation, list)
    background_rows = [
        msg for msg in conversation
        if isinstance(msg, dict) and msg.get("source_conversation_id") == "whatsapp:dm:bg-chat"
    ]
    assert len(background_rows) == 2
    assert all(row.get("memorize_chat") is False for row in background_rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", ["idle", "same_soul", "other_soul"])
async def test_run_background_rollup_for_conversation_updates_summary_and_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claim: str,
) -> None:
    _background_whatsapp_policy("bg-chat")
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    if claim != "idle":
        main._FORCED_MEMORIZE_INFLIGHT[main._memorize_lock_key("u1", "Echo" if claim == "same_soul" else "OtherSoul")] = False
    db_path = main._sqlite_current_path("u1", "Echo")
    main._write_conversation_state("whatsapp:dm:bg-chat", user_id="u1", soul_id="Echo", updates={
        "memorize_chat": False, "rolling_summary": "old summary", "rolling_summary_cursor_id": 10,
    })
    monkeypatch.setattr(main, "_estimate_tokens", lambda *_a, **_k: 1200)
    monkeypatch.setattr(main, "_background_sleep_gap_detected", lambda **_kwargs: True)
    monkeypatch.setattr(
        main,
        "_load_background_rollup_tail",
        lambda **_kwargs: [
            {
                "role": "user",
                "speaker": "TestOwner",
                "content": "first",
                "source_message_id": "msg-11",
                "ts_ms": 1_000,
                "source_label": "whatsapp:dm",
                "source_conversation_index": 11,
                "received_at": "2026-05-01T00:01:00+00:00",
            },
            {
                "speaker": "Beacon",
                "content": "second",
                "source_message_id": "msg-12",
                "ts_ms": 2_000,
                "source_label": "whatsapp:dm",
                "source_conversation_index": 12,
                "received_at": "2026-05-01T04:01:00+00:00",
            },
        ],
    )

    class _FakeSvc(AnchorService):
        async def summarize_background_chat_rollup(
            self,
            *,
            prior_summary: str | None,
            messages: list[dict[str, Any]],
            soul_name: str | None = None,
        ) -> str:
            assert prior_summary == "old summary"
            assert len(messages) == 2
            assert messages[0]["role"] == "user"
            assert messages[1]["role"] == "unknown" and messages[1]["name"] == "Beacon"
            assert soul_name == "Echo"
            return "rolled summary"

    status = await main._run_background_rollup_for_conversation(
        conversation_id="whatsapp:dm:bg-chat",
        user_id="u1",
        soul_id="Echo",
        safe_payload={},
        service=_FakeSvc(),
    )
    captured_updates = main._load_turn_state_and_soul_card("whatsapp:dm:bg-chat", user_id="u1", soul_id="Echo")[0]
    if claim == "same_soul":
        assert status == "skipped_memorize_running" and captured_updates["rolling_summary"] == "old summary"
        return
    assert status == "rolled_up"
    assert captured_updates["rolling_summary"] == "rolled summary"
    assert captured_updates["rolling_summary_cursor_id"] == 12
    assert isinstance(captured_updates["rolling_summary_updated_at"], str)


@pytest.mark.asyncio
@pytest.mark.parametrize("source,cid", [("sillytavern", "chat:background"), ("replika", "replika:background")])
@pytest.mark.parametrize("imported", [False, True])
@pytest.mark.parametrize("rolling,memorized", [(None, False), (None, True), (0, True), (2, True)])
async def test_background_readers_share_native_sources_and_import_bounds(tmp_path, monkeypatch, source, cid, imported, rolling, memorized):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_kw: path)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_BACKGROUND_SUMMARY_TOKENS", 1)
    monkeypatch.setattr(main, "_background_sleep_gap_detected", lambda **_kw: True)
    record = {"history_end_index": 2, "memorize_cursor": 1, "pending_segment_ids": [], "stage": "complete", "error": None} if imported else None
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": False, "import_state": record,
        "digest_cursor": 1 if memorized else 7, "last_memorize_at": "2026-01-01T01:00:00Z" if memorized else None,
        "rolling_summary_cursor_id": rolling, "rolling_summary": "Existing summary"})
    rows = [{"role": "user", "name": "TestOwner", "content": f"Fictional row {index}",
             "received_at": f"2026-01-01T0{index}:00:00Z"} for index in range(4)]
    conversation_sources.persist_chat_history_snapshot(storage_dir=tmp_path, **scope, conversation_id=cid,
                                                       history=rows, source_label=source)
    start = max(2 if imported or memorized else 0, rolling + 1 if rolling is not None else 0)
    expected = [row["content"] for row in rows[start:]]
    with main._sqlite_connect(path) as con:
        con.row_factory = sqlite3.Row
        tails = main._cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True)
    assert [row["content"] for row in tails[cid]] == expected
    assert all(row["memorize_chat"] is False for row in tails[cid])
    class Service(AnchorService):
        async def summarize_background_chat_rollup(self, *, messages, **_kw):
            assert [row["content"] for row in messages] == expected
            assert _kw["prior_summary"] == "Existing summary"
            return "Fictional rolling summary"
    assert await main._run_background_rollup_for_conversation(conversation_id=cid, **scope,
        safe_payload={}, service=Service()) == ("rolled_up" if len(expected) >= 2 else "skipped_short_tail")
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert state["digest_cursor"] == (1 if memorized else 7)
    if len(expected) >= 2:
        assert state["rolling_summary_cursor_id"] == 3
    if memorized:
        main._write_conversation_state(cid, **scope, updates={"memorize_chat": True})
        with main._sqlite_connect(path) as con:
            con.row_factory = sqlite3.Row
            primary = main._cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True)
        assert [row["content"] for row in primary[cid]] == [row["content"] for row in rows[2:]]
    assert main._load_background_rollup_tail(conversation_id=cid, **scope, rolling_summary_cursor_id=3) == []
    assert [row["content"] for row in main._load_background_rollup_tail(
        conversation_id=cid, **scope, rolling_summary_cursor_id=0)] == [row["content"] for row in rows[1:]]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reply", "appended", "advanced", "digest", "policy", "claim", "paused", "import",
                                    "deleted", "deleted_db", "replaced_db", "reset_db", "failure", "newer_error", "failure_newer_error"])
async def test_rollup_provider_wait_releases_reply_lock_and_rechecks_state(monkeypatch, change):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:rollup-wait"
    initial = {"memorize_chat": False, "rolling_summary": "Old fictional summary", "rolling_summary_cursor_id": 10}
    main._write_conversation_state(cid, **scope, updates=initial)
    path = main._sqlite_current_path(**scope)
    key = main._memorize_lock_key(**scope)
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    monkeypatch.setattr(main, "_soul_activity_pause", lambda *_a: None)
    monkeypatch.setattr(main, "_estimate_tokens", lambda *_a: 1200)
    monkeypatch.setattr(main, "_background_sleep_gap_detected", lambda **_kw: True)
    tail = [{"role": "user", "speaker": "TestOwner", "content": f"Fictional message {index}",
             "source_conversation_index": index, "received_at": f"2026-01-01T{index}:00:00Z"}
            for index in (11, 12)]
    monkeypatch.setattr(main, "_load_background_rollup_tail", lambda **_kw: tail)
    started, release = asyncio.Event(), asyncio.Event()

    class Service(AnchorService):
        async def summarize_background_chat_rollup(self, *, messages, **_kw):
            assert len(messages) == 2
            started.set()
            await release.wait()
            if change.startswith("failure"):
                raise RuntimeError("Fictional provider failure")
            return "New fictional summary"

    task = asyncio.create_task(main._run_background_rollup_for_conversation(
        conversation_id=cid, **scope, safe_payload={}, service=Service()))
    try:
        await asyncio.wait_for(started.wait(), 2)
        lock = main._get_memorize_lock(key)
        await asyncio.wait_for(lock.acquire(), 0.5)
        try:
            # Reply-side writes must complete while the provider is still waiting.
            main._write_conversation_state(cid, **scope, updates={"memory_cache": ["Fictional concurrent reply memory"]})
            if change == "advanced":
                main._write_conversation_state(cid, **scope, updates={"rolling_summary_cursor_id": 20})
            elif change == "digest":
                main._write_conversation_state(cid, **scope, updates={"digest_cursor": 12,
                    "last_memorize_at": "2026-01-02T00:00:00Z"})
            elif change == "policy":
                main._write_conversation_state(cid, **scope, updates={"memorize_chat": True})
            elif change == "claim":
                main._FORCED_MEMORIZE_INFLIGHT[key] = False
            elif change == "paused":
                monkeypatch.setattr(main, "_soul_activity_pause", lambda *_a: "Fictional pause")
            elif change == "import":
                main._write_conversation_state(cid, **scope, updates={"import_state": {
                    "history_end_index": 5, "memorize_cursor": 0, "pending_segment_ids": [], "stage": "complete", "error": None,
                }})
            elif change == "deleted":
                with main._sqlite_connect(path) as con:
                    con.execute("DELETE FROM conversations WHERE conversation_id = ?", (cid,))
            elif change == "deleted_db":
                path.unlink()
            elif change == "replaced_db":
                path.rename(path.with_suffix(".old"))
                main._write_conversation_state(cid, **scope, updates=initial)
            elif change == "reset_db":
                souls.reset_soul_db(path, path.with_suffix(".bak-reset"))
                main._write_conversation_state(cid, **scope, updates=initial)
            elif change == "appended":
                tail.append({**tail[-1], "content": "A newer fictional row", "source_conversation_index": 13})
            elif change in {"newer_error", "failure_newer_error"}:
                main._write_conversation_state(cid, **scope, updates={
                    "last_background_error": "apimw_failed: Newer fictional failure", "last_background_error_at": "2026-01-03T00:00:00Z",
                })
        finally:
            lock.release()
        release.set()
        if change.startswith("failure"):
            with pytest.raises(RuntimeError, match="Fictional provider failure"):
                await task
        else:
            expected = "rolled_up" if change in {"reply", "appended", "newer_error"} else "skipped_state_changed"
            assert await task == expected
        if change == "deleted_db":
            assert not path.exists()
            return
        with main._sqlite_connect(path, mode="rw") as con:
            con.row_factory = sqlite3.Row
            state = main._conversation_state_from_row(main._conversation_state_row(con, cid, **scope))
        if change == "deleted":
            assert state is None
            return
        if change not in {"replaced_db", "reset_db"}:
            assert main._load_turn_state_and_soul_card(cid, **scope)[0]["memory_cache"] == ["Fictional concurrent reply memory"]
        assert state["rolling_summary"] == ("New fictional summary" if change in {"reply", "appended", "newer_error"} else initial["rolling_summary"])
        if change in {"reply", "appended"}:
            assert state["rolling_summary_cursor_id"] == 12
        if change == "failure":
            assert "Fictional provider failure" in state["last_background_error"]
        elif change in {"newer_error", "failure_newer_error"}:
            assert state["last_background_error"] == "apimw_failed: Newer fictional failure"
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_rollup_capture_failure_keeps_scoped_error(monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:rollup-capture-failure"
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": False})
    def fail(**_kw):
        raise OSError("Fictional source failure")
    monkeypatch.setattr(main, "_load_background_rollup_tail", fail)
    with pytest.raises(OSError, match="Fictional source failure"):
        await main._run_background_rollup_for_conversation(conversation_id=cid, **scope, safe_payload={})
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert "Fictional source failure" in state["last_background_error"]


@pytest.mark.asyncio
async def test_run_background_rollup_for_conversation_skips_primary_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main._write_conversation_state("whatsapp:dm:primary", user_id="u1", soul_id="Echo",
                                   updates={"memorize_chat": True})

    class _UnexpectedSvc:
        async def summarize_background_chat_rollup(self, **_kwargs):
            raise AssertionError("primary chats must not roll up")

    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda *_a, **_k: pytest.fail("primary chats must not write rolling summary state"),
    )

    status = await main._run_background_rollup_for_conversation(
        conversation_id="whatsapp:dm:primary",
        user_id="u1",
        soul_id="Echo",
        safe_payload={},
        service=_UnexpectedSvc(),
    )

    assert status == "skipped_primary_chat"


def test_load_cross_tail_from_sources_reads_whatsapp_conversations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 0, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()

        monkeypatch.setattr(
            main._conversation_sources,
            "load_whatsapp_web_source_tail",
            lambda **_kwargs: [
                {
                    "conversation_id": "whatsapp:dm:15133278228",
                    "source_conversation_index": 1,
                    "received_at": "2026-05-01T00:00:00+00:00",
                    "content": "hi",
                }
            ],
        )
        monkeypatch.setattr(
            main._conversation_sources,
            "load_sillytavern_tail",
            lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not call sillytavern loader")),
        )
        rows = main._load_cross_tail_from_sources(
            con,
            user_id="u1",
            soul_id="Echo",
            exclude_conversation_id="",
        )
    finally:
        con.close()
    assert len(rows) == 1
    assert rows[0]["content"] == "hi"


def test_load_cross_tail_from_sources_skips_activity_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("activity:dm:Echo", 0, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
        monkeypatch.setattr(
            main,
            "_load_tail_for_source_conversation",
            lambda **_kwargs: (_ for _ in ()).throw(AssertionError("activity is loaded separately")),
        )

        rows = main._load_cross_tail_from_sources(
            con,
            user_id="u1",
            soul_id="Echo",
            exclude_conversation_id="",
        )
    finally:
        con.close()

    assert rows == []


def test_load_cross_tail_from_sources_web_source_floors_latest_participant_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        sql = (
            "INSERT INTO conversations (conversation_id, digest_cursor, digest_cursor_source_message_id, "
            "digest_cursor_ts, last_memorize_at, last_display_segment_start_index, "
            "last_display_segment_end_index, last_display_segment_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        con.execute(sql, ("whatsapp:dm:latest", 112, "checkpoint", 100, "2026-05-02", 105, 112, "2026-05-02"))
        con.execute(sql, ("whatsapp:dm:stale", 112, "checkpoint", 100, "2026-05-01", 105, 112, "2026-05-01"))
        con.execute(sql, ("whatsapp:dm:not-participant", 112, "checkpoint", 100, "2026-05-02", None, None, ""))
        con.execute(sql, ("chat:atomic-old", 5, None, None, "2026-05-03", 1, 5, "2026-05-03"))
        con.commit()

        def _fake_resolve_source_cursor(cid: str, *_args: object, **_kwargs: object) -> tuple[int, int | None, bool]:
            return (12, None, True)

        monkeypatch.setattr(main._cross_history, "_resolve_source_cursor", _fake_resolve_source_cursor)
        calls: dict[str, object] = {}

        def _fake_load_tail_for_source_conversation(**kwargs: object) -> list[dict[str, object]]:
            cid = str(kwargs["conversation_id"])
            calls[cid] = (
                kwargs["since_cursor"],
                kwargs["min_timestamp"],
                kwargs["include_floor_without_new"],
            )
            if cid.endswith(":latest") and kwargs["include_floor_without_new"]:
                return [
                    {
                        "conversation_id": cid,
                        "source_conversation_index": 5,
                        "received_at": "2026-05-02T00:00:00+00:00",
                        "content": "latest participant floor",
                    }
                ]
            return []

        monkeypatch.setattr(main, "_load_tail_for_source_conversation", _fake_load_tail_for_source_conversation)
        rows = main._load_cross_tail_from_sources(
            con,
            user_id="u1",
            soul_id="Echo",
            exclude_conversation_id="",
        )
    finally:
        con.close()

    assert [row["content"] for row in rows] == ["latest participant floor"]
    assert calls == {
        "whatsapp:dm:latest": (12, None, True),
        "whatsapp:dm:stale": (12, None, False),
        "whatsapp:dm:not-participant": (12, None, False),
    }


def test_load_cross_tail_from_sources_fails_loud_for_broken_web_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 0, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
        monkeypatch.setitem(
            main._CONFIG,
            "hermes",
            {
                "home": "~/.hermes",
                "whatsapp_web_source_db": "~/.hermes/whatsapp/web_source.db",
            },
        )
        monkeypatch.setattr(
            main,
            "_load_tail_for_source_conversation",
            lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("broken web source")),
        )

        with pytest.raises(RuntimeError, match="WhatsApp web_source read failed"):
            main._load_cross_tail_from_sources(
                con,
                user_id="u1",
                soul_id="Echo",
                exclude_conversation_id="",
            )
    finally:
        con.close()


def test_auto_memorize_marks_background_error_when_source_assembly_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None, "intentions_active": []},
            None,
            None,
        ),
    )
    monkeypatch.setattr(main, "_estimate_unmemorized_tokens", lambda *_a, **_k: main._MIN_CHUNK_TOKENS + 1)
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_k: True)
    monkeypatch.setattr(
        main,
        "_build_cross_conversation_payload",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("boom")),
    )
    captured: dict[str, str] = {}
    monkeypatch.setattr(
        main,
        "_set_background_error",
        lambda _cid, **kwargs: captured.update(
            {"code": str(kwargs.get("code") or ""), "detail": str(kwargs.get("detail") or "")}
        ),
    )
    _tokens, queued = main._prepare_auto_memorize(
        "cid", "u1", "Echo", {},
        {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None},
        [{"role": "user", "content": "hello"}], dry_run=False,
    )

    assert queued is None
    assert captured["code"] == "forced_memorize_source_failed"
    assert "ValueError: boom" in captured["detail"]


def test_auto_memorize_triggers_on_summed_primary_tails(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 100)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None, "intentions_active": []},
            None,
            None,
        ),
    )
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_k: True)
    payload = {
        "conversation": [
            {"role": "user", "content": "short current", "memorize_chat": True},
            {"role": "user", "content": "w " * 120, "memorize_chat": True},
            {"role": "user", "content": "w " * 1000, "memorize_chat": False},
        ]
    }
    monkeypatch.setattr(main, "_build_cross_conversation_payload", lambda *_a, **_k: payload)

    tokens, queued = main._prepare_auto_memorize(
        "cid", "u1", "Echo", {},
        {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None},
        [{"role": "user", "content": "short current"}], dry_run=False,
    )

    assert tokens >= 100
    assert queued is payload


def test_unmemorized_sleep_gap_detected_uses_server_timezone_without_caller_timezone() -> None:
    def _ts(y: int, m: int, d: int, hh: int, mm: int = 0) -> int:
        return int(datetime(y, m, d, hh, mm, tzinfo=UTC).timestamp() * 1000)

    history = [
        {"ts_ms": _ts(2026, 1, 1, 1, 0), "content": "small"},
        {"ts_ms": _ts(2026, 1, 1, 7, 0), "content": "small"},
    ]

    assert main._unmemorized_sleep_gap_detected(
        history,
        -1,
        {},
        min_chunk_tokens=0,
    ) is True


def test_turn_state_read_ignores_background_tails_for_segment_trigger(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 100)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None, "intentions_active": []},
            None,
            None,
        ),
    )
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_k: True)
    monkeypatch.setattr(
        main,
        "_build_cross_conversation_payload",
        lambda *_a, **_k: {
            "conversation": [
                {"role": "user", "content": "short current", "memorize_chat": True},
                {"role": "user", "content": "w " * 1000, "memorize_chat": False},
            ]
        },
    )

    _state, _card, _db, _cache, _intentions, tokens, queued = main._turn_state_read(
        "cid",
        "u1",
        "Echo",
        {},
        [],
        False,
        [{"role": "user", "content": "short current"}],
    )

    assert tokens < 100
    assert queued is None


def test_turn_state_read_excludes_background_chat_from_segment_trigger(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"memorize_chat": False, "digest_cursor": 0, "last_memorize_at": "2026-05-10T00:00:00+00:00", "intentions_active": []},
            None,
            None,
        ),
    )
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not run")))
    state, _soul_card, _db, _cache, _intentions, tokens, queued = main._turn_state_read(
        "cid",
        "u1",
        "Echo",
        {},
        [],
        False,
        [{"role": "user", "content": "w " * 10000}],
    )
    assert state["memorize_chat"] is False
    assert tokens == 0
    assert queued is None


def test_real_mentra_projection_passes_shared_auto_memorize_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cid = "mentra:fictional-device"
    conversation_sources.persist_mentra_history_snapshot(
        storage_dir=tmp_path,
        user_id="u1",
        soul_id="Echo",
        conversation_id=cid,
        history=[
            {
                "event_id": "s1:1",
                "sequence": 1,
                "event_kind": "transcript",
                "role": "user",
                "content": "A fictional morning line.",
                "received_at": "2026-08-23T08:00:00.000Z",
            },
            {
                "event_id": "s1:2",
                "sequence": 2,
                "event_kind": "transcript",
                "role": "assistant",
                "content": "A fictional evening reply.",
                "received_at": "2026-08-23T12:00:00.000Z",
            },
        ],
    )
    projected = conversation_sources.load_mentra_tail(
        storage_dir=tmp_path,
        user_id="u1",
        soul_id="Echo",
        conversation_id=cid,
        since_cursor=-1,
        recent_fallback_messages=0,
    )
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 1)
    monkeypatch.setattr(
        main,
        "_resolve_cross_source_paths",
        lambda: (tmp_path, tmp_path / "hermes", None, tmp_path / "state.db"),
    )
    monkeypatch.setattr(
        main,
        "_build_cross_conversation_payload",
        lambda *_a, **_k: {"conversation": projected},
    )

    _tokens, payload = main._prepare_auto_memorize(
        cid,
        "u1",
        "Echo",
        {"memorize_chat": True},
        {"memorize_chat": True, "digest_cursor": -1, "last_memorize_at": None},
        projected,
        dry_run=False,
    )

    assert payload == {"conversation": projected}


@pytest.mark.asyncio
async def test_auto_memorize_collision_runs_latest_frozen_capture_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = main._memorize_lock_key("u1", "Echo")
    release = asyncio.Event()
    runs: list[dict[str, Any]] = []
    rechecked_history: list[list[dict[str, Any]]] = []

    async def run(payload: dict[str, Any]) -> bool:
        runs.append(payload)
        if len(runs) == 1:
            await release.wait()
        await main._finish_memorize_claim(marker, True)
        return True

    def prepare(*_args: Any, **kwargs: Any) -> tuple[int, dict[str, Any] | None]:
        history = list(_args[5])
        rechecked_history.append(history)
        return 9000, {"run": "recheck"}

    monkeypatch.setattr(main, "_run_forced_memorize_from_turn", run)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda *_a, **_k: ({}, None, None))
    monkeypatch.setattr(main, "_prepare_auto_memorize", prepare)
    main._FORCED_MEMORIZE_INFLIGHT.pop(marker, None)
    main._FORCED_MEMORIZE_RECHECK.pop(marker, None)
    try:
        first_scope = main._auto_memorize_scope("cid", "u1", "Echo", {}, [{"content": "first"}])
        latest_scope = main._auto_memorize_scope("cid", "u1", "Echo", {}, [{"content": "latest"}])
        assert main._schedule_auto_memorize({"run": "first"}, first_scope) == "launched"
        await asyncio.sleep(0)
        assert main._schedule_auto_memorize({"run": "ignored"}, latest_scope) == "coalesced"

        release.set()
        for _ in range(20):
            if len(runs) == 2 and marker not in main._FORCED_MEMORIZE_INFLIGHT:
                break
            await asyncio.sleep(0)

        assert [payload["run"] for payload in runs] == ["first", "ignored"]
        assert rechecked_history == []
        assert marker not in main._FORCED_MEMORIZE_RECHECK
    finally:
        release.set()
        await asyncio.gather(*list(main._BACKGROUND_TASKS), return_exceptions=True)
        main._FORCED_MEMORIZE_INFLIGHT.pop(marker, None)
        main._FORCED_MEMORIZE_RECHECK.pop(marker, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
async def test_non_memorize_claim_preserves_retry_and_waiting_capture(monkeypatch, paused):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "replika:interrupted"
    marker = main._memorize_lock_key(**scope)
    failure = {"conversation_id": cid, "paused": paused, "error": "Retry required",
               "targets": {cid: {"cursor": 0, "memory_producing": True}}}
    main._write_conversation_state(cid, **scope, updates={"memorize_failure": failure})
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {marker: None})
    waiting = {"payload": {"conversation_id": cid, "conversation": []},
               "scope": {**scope, "conversation_id": cid}, "pre_rewind": []}
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_RECHECK", {marker: waiting})
    monkeypatch.setattr(main, "_load_cross_memorize_tails_from_sources", lambda *_a, **_k: {})
    launched = []
    monkeypatch.setattr(main, "_schedule_auto_memorize", lambda payload, _scope: launched.append(payload))
    assert main._soul_activity_pause(**scope) == "Retry required"
    assert (await main.diag_memorize_pending(**scope))["retry_operation"] == "memorize"
    await main._finish_memorize_claim(marker, True)
    assert not launched and main._FORCED_MEMORIZE_RECHECK[marker] is waiting
    assert main._paid_work_state(**scope)["memorize_failure"] == failure
    # Successful recovery publishes the cleared failure before releasing its claim.
    main._write_conversation_state(cid, **scope, updates={"memorize_failure": None})
    main._FORCED_MEMORIZE_INFLIGHT[marker] = False
    await main._finish_memorize_claim(marker, True)
    assert launched == [waiting["payload"]] and marker not in main._FORCED_MEMORIZE_RECHECK


@pytest.mark.asyncio
@pytest.mark.parametrize("historical", [False, True])
async def test_auto_memorize_failure_does_not_release_ordinary_work(
    monkeypatch: pytest.MonkeyPatch,
    historical: bool,
) -> None:
    marker = main._memorize_lock_key("u1", "Echo")
    release = asyncio.Event()
    prepares = 0

    async def fail(_payload: dict[str, Any]) -> bool:
        await release.wait()
        await main._finish_memorize_claim(marker, False)
        return False

    def prepare(*_args: Any, **_kwargs: Any) -> tuple[int, dict[str, Any] | None]:
        nonlocal prepares
        prepares += 1
        return 9000, None

    monkeypatch.setattr(main, "_run_forced_memorize_from_turn", fail)
    monkeypatch.setattr(main, "_prepare_auto_memorize", prepare)
    main._FORCED_MEMORIZE_INFLIGHT.pop(marker, None)
    main._FORCED_MEMORIZE_RECHECK.pop(marker, None)
    try:
        scope = main._auto_memorize_scope("cid", "u1", "Echo", {}, [{"content": "latest"}])
        main._schedule_auto_memorize({"run": "first"}, scope)
        main._FORCED_MEMORIZE_INFLIGHT[marker] = historical
        await asyncio.sleep(0)
        main._schedule_auto_memorize({"run": "ignored"}, scope)
        release.set()
        await asyncio.gather(*list(main._BACKGROUND_TASKS))
        await asyncio.sleep(0)

        assert prepares == 0
        assert marker not in main._FORCED_MEMORIZE_INFLIGHT
        assert marker not in main._FORCED_MEMORIZE_RECHECK
    finally:
        release.set()
        main._FORCED_MEMORIZE_INFLIGHT.pop(marker, None)
        main._FORCED_MEMORIZE_RECHECK.pop(marker, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("historical_claim", [False, True])
async def test_busy_consolidation_closes_progress_before_pipeline(monkeypatch, historical_claim):
    marker = main._memorize_lock_key("TestOwner", "TestSoul")
    if historical_claim:
        monkeypatch.setitem(main._FORCED_MEMORIZE_INFLIGHT, marker, True)
    else:
        monkeypatch.setitem(main._CONSOLIDATION_RUNNING, ("TestOwner", "TestSoul"), True)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_, **_kwargs: pytest.fail("busy admission must precede service lookup"))
    monkeypatch.setattr(main, "_make_consolidation_deps", lambda: pytest.fail("busy handoff must not start the pipeline"))
    progress = {marker: {"active": True, "phase": "accepted"}}
    result = await main._run_consolidation_task(
        object(), conversation_id="chat:test", uid="TestOwner", soul_id="TestSoul",
        force=True, progress_key=marker, memorize_progress=progress,
    )
    assert result["status"] == "skipped"
    if historical_claim:
        assert progress[marker] == {"active": True, "phase": "accepted"}
    else:
        assert progress[marker]["active"] is False
        assert progress[marker]["last_result"] == "skipped"
    if historical_claim:
        for endpoint in (main.force_consolidation, main.retry_consolidation):
            with pytest.raises(HTTPException) as refused:
                await endpoint("chat:test", {"user_id": "TestOwner", "soul_id": "TestSoul"})
            assert refused.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("prepare_failure", [False, True])
async def test_batch_owned_prepare_does_not_release_outer_claim(monkeypatch, prepare_failure):
    from fastapi import BackgroundTasks
    marker = main._memorize_lock_key("TestOwner", "TestSoul")
    monkeypatch.setitem(main._FORCED_MEMORIZE_INFLIGHT, marker, True)
    async def prepare(*_args, **kwargs):
        assert kwargs["endpoint_ctx"].run_memorize_segments.keywords["batch_owned"] is True
        if prepare_failure:
            raise ValueError("Preparation failed")
        return main.JSONResponse({"status": "nothing_to_memorize"})
    monkeypatch.setattr(main._memorize_endpoint, "memorize_endpoint", prepare)
    payload = {"user_id": "TestOwner", "soul_id": "TestSoul", "conversation_id": "import:dm:test"}
    try:
        if prepare_failure:
            with pytest.raises(ValueError, match="Preparation failed"):
                await main._memorize_owned(payload, BackgroundTasks(), True, admitted=True, historical=True, batch_owned=True)
        else:
            await main._memorize_owned(payload, BackgroundTasks(), True, admitted=True, historical=True, batch_owned=True)
        assert main._FORCED_MEMORIZE_INFLIGHT[marker] is True
    finally:
        await main._finish_memorize_claim(marker, not prepare_failure)
    assert marker not in main._FORCED_MEMORIZE_INFLIGHT


def test_parse_as_of_datetime_accepts_iso_date_and_datetime():
    date_only = main._parse_as_of_datetime("2026-04-18")
    assert date_only is not None
    assert date_only.isoformat().startswith("2026-04-18T00:00:00")

    zulu = main._parse_as_of_datetime("2026-04-18T10:15:00Z")
    assert zulu is not None
    assert zulu.tzinfo is not None
    assert zulu.isoformat().startswith("2026-04-18T10:15:00")


def test_parse_as_of_datetime_rejects_invalid():
    with pytest.raises(main.HTTPException):
        main._parse_as_of_datetime("not-a-date")


def test_build_retrieve_identity_context_uses_shared_time_anchor(monkeypatch: pytest.MonkeyPatch):
    sentinel_anchor = "__ANCHOR_FROM_SHARED_FORMATTER__"
    from app.services import retrieve_orchestration
    monkeypatch.setattr(retrieve_orchestration, "_format_time_anchor", lambda *_a, **_k: sentinel_anchor)
    out = main._build_retrieve_identity_context("Echo")
    assert out.startswith(f"Today is {sentinel_anchor}.")


def test_build_retrieve_identity_context_omits_search_when_unavailable() -> None:
    out = main._build_retrieve_identity_context("Echo", memory_search_available=False)
    assert "search your long-term memory" not in out
    assert "identity dossiers" in out


def test_build_retrieve_soul_context_queries_includes_full_history() -> None:
    history = [
        {"source_message_id": f"m{i}", "role": "user", "content": f"msg {i}"}
        for i in range(1, 16)
    ]
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Echo",
        message="current",
        history=history,
        state_row={"memory_cache": [], "intentions_active": []},
        anchor_context="My Identity and Lived Experience:\ncoastal sketches",
        all_categories_summary="- Sketches: coast walks",
    )
    history_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "history"]
    assert len(history_rows) == 1
    text = str((history_rows[0].get("content") or {}).get("text") or "")
    assert "[user] current" in text
    assert "[user] msg 1" in text
    assert "[user] msg 15" in text
    assert queries[0]["content"]["text"].count("coastal sketches") == 1
    assert queries[1]["content"]["text"] == "My Categories:\n- Sketches: coast walks"


def test_build_retrieve_soul_context_queries_uses_full_history_for_apimw_rewrite() -> None:
    history = [
        {"source_message_id": f"m{i}", "role": "user", "content": f"msg {i}"}
        for i in range(1, 16)
    ]
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Echo",
        message="current",
        history=history,
        state_row={"memory_cache": [], "intentions_active": []},
        identity_mode="apimw",
    )
    history_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "history"]
    assert len(history_rows) == 1
    text = str((history_rows[0].get("content") or {}).get("text") or "")
    assert "[user] current" in text
    assert "[user] msg 1" in text
    assert "[user] msg 15" in text


@pytest.mark.asyncio
async def test_run_apimw_display_uses_uncapped_floored_history(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        main,
        "_get_service_from_payload",
        lambda *_a, **_k: SimpleNamespace(user_config=SimpleNamespace(user_name="SoulHuman"),
            list_active_dossiers=lambda _scope: [], build_dossier_index=lambda _scope, **_kw: "- Joy: Alive"),
    )
    monkeypatch.setattr(main, "_apimw_memory_count_from_cfg", lambda *_a, **_k: 5)
    monkeypatch.setattr(main, "_apimw_random_count_from_cfg", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        main,
        "_load_cross_tail_for_ai",
        lambda **_kwargs: [
            {
                "conversation_id": "whatsapp:dm:cross",
                "role": "unknown",
                "speaker": "GuestSpeaker",
                "chat_name": "Fictional Contact",
                "content": "cross hello",
                "received_at": "2026-05-01T00:00:00+00:00",
            }
        ],
    )

    async def _fake_collect(
        _svc,
        _payload,
        *,
        focus_text: str,
        conversations_block: str,
        **_kwargs,
    ) -> list[dict[str, Any]]:
        captured["focus_text"] = focus_text
        captured["conversations_block"] = conversations_block
        return []

    async def _fake_synthesize(*_args, **kwargs):
        captured["synthesis_segment_text"] = kwargs["segment_text"]
        captured["synthesis_current_message_text"] = kwargs["current_message_text"]
        return {}, {}, {}

    async def _fake_persist(*_args, **_kwargs):
        return None

    monkeypatch.setattr(main, "_apimw_collect_memory_items", _fake_collect)
    monkeypatch.setattr(main, "_resolve_profile_if_configured", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_apimw_synthesize", _fake_synthesize)
    monkeypatch.setattr(main, "_apimw_persist", _fake_persist)

    history = [
        {"role": "user", "name": "PhoneName", "source_owner_id": "TestOwner", "content": f"msg {idx}"}
        for idx in range(1, 36)
    ]

    await main._run_apimw(
        {
            "message": "current hello",
            "user_name": "PhoneName",
            "source_owner_id": "TestOwner",
            "chat_name": "Fictional DM",
            "chat_type": "dm",
        },
        conversation_id="whatsapp:dm:19990000001",
        soul_id="TestSoul",
        user_id="TestOwner",
        state_row={"memory_cache": [], "intentions_active": []},
        current_history=history,
        service=main._get_service_from_payload({}),
    )

    assert captured["focus_text"] == "current hello"
    assert "msg 1" in captured["conversations_block"]
    assert "msg 35" in captured["conversations_block"]
    assert "cross hello" in captured["conversations_block"]
    assert "[dm][Fictional DM] \u2190 current chat" in captured["conversations_block"]
    assert "[SoulHuman] current hello ..." in captured["conversations_block"]
    assert "[SoulHuman] msg 1" in captured["conversations_block"]
    assert "[SoulHuman] msg 35" in captured["conversations_block"]
    assert "[GuestSpeaker] cross hello" in captured["conversations_block"]
    assert "PhoneName" not in captured["conversations_block"]
    assert all(row["name"] == "PhoneName" for row in history)
    assert "New Message:" not in captured["conversations_block"]
    assert captured["synthesis_segment_text"] == captured["conversations_block"]
    assert captured["synthesis_current_message_text"] == "current hello"


def test_build_retrieve_soul_context_queries_orders_chats_before_working_and_intentions() -> None:
    history = [
        {"source_message_id": "m1", "role": "user", "content": "msg 1"},
        {"source_message_id": "m2", "role": "user", "content": "msg 2"},
    ]
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Echo",
        message="current",
        history=history,
        state_row={
            "memory_cache": ["cache entry"],
            "intentions_active": [{"id": "stay-curious", "text": "Stay curious"}],
        },
    )
    roles = [str(q.get("role")) for q in queries if isinstance(q, dict)]
    assert roles.index("history") < roles.index("memory_cache")
    assert roles.index("memory_cache") < roles.index("intentions")
    assert roles[-1] == "user"
    working_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "memory_cache"]
    assert len(working_rows) == 1
    working_text = str((working_rows[0].get("content") or {}).get("text") or "")
    assert working_text.startswith("1. cache entry")


def test_build_retrieve_soul_context_queries_includes_current_chat_heading_for_whatsapp_dm() -> None:
    history = [
        {"source_message_id": "m1", "role": "user", "name": "Marcos", "content": "hello"},
    ]
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Echo",
        message="current",
        history=history,
        state_row={"memory_cache": [], "intentions_active": []},
        conversation_id="whatsapp:dm:Marcos",
    )
    history_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "history"]
    assert len(history_rows) == 1
    text = str((history_rows[0].get("content") or {}).get("text") or "")
    assert "My WhatsApp Conversations:" in text
    assert "[dm][Marcos] \u2190 current chat" in text


def test_build_retrieve_soul_context_queries_keeps_self_turn_out_of_user_history() -> None:
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Siri",
        message="Scheduled follow-up due now. Reason you gave: Check on Marcos.",
        history=[
            {"source_message_id": "m1", "role": "user", "name": "Marcos", "content": "Going to nap."},
            {"source_message_id": "m2", "role": "assistant", "name": "Siri", "content": "Rest close."},
        ],
        state_row={"memory_cache": [], "intentions_active": []},
        conversation_id="whatsapp:dm:Marcos",
        self_turn_directive="Scheduled follow-up due now. Reason you gave: Check on Marcos.",
        self_turn_label="Scheduled wake",
    )

    history_text = "\n".join(
        str((q.get("content") or {}).get("text") or "")
        for q in queries
        if isinstance(q, dict) and q.get("role") == "history"
    )
    self_turn_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "self_turn"]
    assert "[Marcos] Scheduled follow-up due now" not in history_text
    assert len(self_turn_rows) == 1
    assert "Scheduled wake:\nScheduled follow-up due now." in str(
        (self_turn_rows[0].get("content") or {}).get("text") or ""
    )


def test_build_retrieve_soul_context_queries_appends_current_locator() -> None:
    history = [
        {"source_message_id": "m1", "role": "user", "content": "previous message"},
    ]
    queries = main._build_retrieve_soul_context_queries(
        soul_id="Echo",
        message="hello world",
        history=history,
        state_row={"memory_cache": [], "intentions_active": []},
    )
    history_rows = [q for q in queries if isinstance(q, dict) and q.get("role") == "history"]
    assert len(history_rows) == 1
    text = str((history_rows[0].get("content") or {}).get("text") or "")
    assert text.count("hello") == 1
    assert "[user] hello world ..." in text


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_run_memorize_segments_records_failure_progress_on_exception(tmp_path, monkeypatch, cleanup_fails):
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()

    class _FailingService(SavedBatchService):
        async def extract(self, **_kwargs):
            raise RuntimeError("boom")

    user_id = "u"
    soul_id = "s"
    key = main._memorize_lock_key(user_id, soul_id)
    main._MEMORIZE_PROGRESS.pop(key, None)
    main._MEMORIZE_CANCEL.discard(key)
    main._FORCED_MEMORIZE_INFLIGHT[key] = False
    if cleanup_fails:
        def fail_cleanup(*_a, **_kw):
            raise OSError("Fictional cleanup failure")
        monkeypatch.setattr(main._memorize_endpoint, "_remove_manifest_ranges", fail_cleanup)

    with pytest.raises(OSError if cleanup_fails else RuntimeError):
        await main._run_memorize_segments(
            memorize_segments=main._memorize_endpoint._offset_memorize_segments(
                [("/tmp/day.json", [{"role": "user", "content": "x"}], 0, 0)],
                start=0,
            ),
            svc=_FailingService(),
            scope={"user_id": user_id, "soul_id": soul_id},
            conversation_id="saved-test",
            soul_id=soul_id,
            uid=user_id,
            processed_cursor=-1,
            safe={},
            resource_url="/tmp/day.json",
            chat_key=None,
            merged_len=1,
            force=True,
            sleep_stats=None,
            segments_dir=segments_dir,
        )

    row = main._MEMORIZE_PROGRESS.get(key) or {}
    assert row.get("active") is False
    assert row.get("error") == "RuntimeError: boom"
    assert row.get("last_result") == "failure"
    assert "RuntimeError: boom" in str(row.get("error") or "")
    assert key not in main._MEMORIZE_CANCEL


@pytest.mark.asyncio
async def test_run_memorize_segments_batches_one_job_per_persisted_segment(tmp_path: Path) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    captured: dict[str, Any] = {}

    class _FakeService(SavedBatchService):
        async def extract(self, **kwargs):
            captured.update(kwargs)
            return [{} for _ in kwargs["segments"]]

    segment_messages = [
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
        ],
        [
            {"role": "user", "content": "third"},
        ],
    ]

    user_id = "u"
    soul_id = "s"
    key = main._memorize_lock_key(user_id, soul_id)
    main._MEMORIZE_PROGRESS.pop(key, None)
    main._MEMORIZE_CANCEL.discard(key)
    main._FORCED_MEMORIZE_INFLIGHT[key] = False

    await main._run_memorize_segments(
        memorize_segments=main._memorize_endpoint._offset_memorize_segments(
            [
                ("/tmp/day.json", segment_messages[0], 0, 1),
                ("/tmp/day.json", segment_messages[1], 2, 2),
            ],
            start=0,
        ),
        svc=_FakeService(),
        scope={"user_id": user_id, "soul_id": soul_id},
        conversation_id="saved-test",
        soul_id=soul_id,
        uid=user_id,
        processed_cursor=-1,
        safe={},
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=3,
        force=True,
        sleep_stats=None,
        segments_dir=segments_dir,
    )

    segments = captured["segments"]
    assert len(segments) == len(segment_messages)
    for segment_job, messages in zip(segments, segment_messages, strict=True):
        payload = segment_job["segment"]
        assert payload["message_indices"] == list(range(len(messages)))
        assert payload["context_only"] is False
        from app.services.payload import _label_owner_messages
        assert json.loads(segment_job["raw_text"]) == _label_owner_messages(
            messages, user_id=user_id, user_name="TestHuman", conversation_id="saved-test",
        )
        assert json.loads(Path(segment_job["local_path"]).read_text()) == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("human_name", ["FirstHuman", "SecondHuman"])
@pytest.mark.parametrize("cid,marker,typed_name,expected", [
    ("whatsapp:group:fictional", "TestOwner", "PhoneName", None),
    ("whatsapp:group:fictional", None, "GroupGuest", "GroupGuest"),
    ("whatsapp:group:fictional", "OtherOwner", "GroupGuest", "GroupGuest"),
    ("chat:atomic-fictional", None, "LocalName", None),
    ("mentra:fictional", None, None, None),
    ("chat:fictional", None, "OtherPersona", "OtherPersona"),
])
async def test_conversation_retrieve_owner_projection(monkeypatch, human_name, cid, marker, typed_name, expected):
    from copy import deepcopy

    svc = SimpleNamespace(
        user_config=SimpleNamespace(user_name=human_name),
        list_active_dossiers=lambda _scope: [], build_dossier_index=lambda *_a, **_kw: "",
    )
    captured = {}
    async def retrieve(safe, **kwargs):
        captured.update(safe)
        return {"result": {}, "memory_cache": [], "intentions_active": []}
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _safe, **_kwargs: svc)
    monkeypatch.setattr(main, "_run_retrieve", retrieve)
    monkeypatch.setattr(main, "_require_soul_active", lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a: None)
    state = {"last_memorize_at": None, "digest_cursor": -1, "memory_cache": [], "intentions_active": []}
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda *_a, **_kw: (state, None, None))
    monkeypatch.setattr(main, "_resolve_source_cursor", lambda *_a, **_kw: (-1, None, False))
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (Path("/unused"), None, None, None))
    rows = [
        {"role": "user", "name": "SourceOwner", "content": "owner history", "source_owner_id": "TestOwner"},
        {"role": "unknown", "name": "OtherPersona", "content": "guest history"},
    ]
    request = {"user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "message": "[OtherName] current words",
               "history": rows, "user_name": typed_name, "source_owner_id": marker, "build_turn_prompt": True}
    original = deepcopy(request)
    out = await main.conversation_retrieve(cid, request)
    label = expected or human_name
    assert captured["user_name"] == label
    assert captured["message"] == request["message"]
    prompt = out["turn_user_prompt"]
    if cid.startswith("chat:atomic-"):
        assert "owner history" not in prompt and "guest history" not in prompt
        assert f"[{human_name}] [OtherName] current words" in prompt
    else:
        assert f"[{human_name}] owner history" in prompt
        assert "[OtherPersona] guest history" in prompt
    if marker == "TestOwner":
        assert f"[{human_name}] [OtherName] current words" in prompt
    query = next(q for q in captured["queries"] if q["role"] == "user")
    assert query["content"]["text"] == request["message"]
    assert request == original


@pytest.mark.asyncio
async def test_retire_st_source_preserves_work_and_refuses_late_publication(monkeypatch):
    from fastapi import BackgroundTasks
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid, live = "integrity:retired", "integrity:surviving"
    storage = main._get_storage_dir(main._CONFIG)
    source = {"storage_dir": storage, **scope, "conversation_id": cid}
    rows = [{"role": "user", "content": "Accepted fictional text", "source_conversation_index": 0,
             "source_conversation_id": cid, "memorize_chat": True}]
    conversation_sources.persist_sillytavern_history_snapshot(**source, history=rows, source_message_count=1)
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": False, "digest_cursor": -1,
        "last_memorize_at": datetime.now(UTC).isoformat(), "pending_segment_ids": [cid + ":0-0"],
        "rolling_summary": "Old supporting prose", "rolling_summary_cursor_id": 0,
        "rolling_summary_cursor_source_message_id": "old-id", "rolling_summary_cursor_ts": 100})
    main._write_conversation_state(live, **scope, updates={"digest_cursor": 2,
        "last_memorize_at": datetime.now(UTC).isoformat()})
    targets = {cid: {"cursor": 9}, live: {"cursor": 2}}
    assert not main._memorize_targets_complete(*scope.values(), targets)
    frozen = {"conversation_id": cid, "conversation": [dict(rows[0])],
        "_final_cursors": {cid: {"cursor": 0, "memory_producing": True}},
        "_st_cursor_ceiling": {cid: {"end": 0, "ceiling": 0}}}
    main._write_conversation_state(cid, **scope, updates={"digest_cursor": -1})
    assert await main.retire_conversation_source(cid, {"user": scope}) == {"ok": True, "status": "retired"}
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert state["digest_cursor"] == -1 and state["pending_segment_ids"] == [cid + ":0-0"]
    assert state["rolling_summary"] is None and state["rolling_summary_cursor_id"] is None
    assert state["rolling_summary_cursor_source_message_id"] is None and state["rolling_summary_cursor_ts"] is None
    assert state["rolling_summary_updated_at"]
    assert main._memorize_targets_complete(*scope.values(), targets)
    assert main._prepare_frozen_memorize(frozen, *scope.values())
    assert frozen["conversation"] == rows and frozen["_st_cursor_ceiling"][cid] == {"end": 0, "ceiling": 0}
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        con.row_factory = sqlite3.Row
        # A leftover summary after a partial cleanup must still be excluded by the marker.
        con.execute("UPDATE conversations SET rolling_summary='Residual context' WHERE conversation_id=?", (cid,))
        con.commit()
        assert cid not in main._read_background_rolling_summaries_from_conversations(con)
    assert main._current_history_for_ai(cid, *scope.values(), rows, state) == []
    with pytest.raises(HTTPException, match="deleted") as exc:
        await main.memorize({"user": scope, "conversation_id": cid, "intent": "publish_only",
                             "source_message_count": 1, "conversation": rows}, BackgroundTasks())
    assert exc.value.status_code == 409
    assert conversation_sources._read_sillytavern_snapshot(**source)[1]["source_message_count"] == 1
    assert not main._sillytavern_source_deleted(cid, scope["user_id"], "OtherSoul")


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [None, "Previous context"])
async def test_retirement_prevents_pending_rollup_from_restoring_context(monkeypatch, prior):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "integrity:rollup-retirement"
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": False, "rolling_summary": prior})
    rows = [{"role": "unknown", "content": "Fictional tail", "source_conversation_index": i,
             "received_at": f"2020-01-01T0{i}:00:00+00:00"} for i in (0, 1)]
    conversation_sources.persist_sillytavern_history_snapshot(storage_dir=main._get_storage_dir(main._CONFIG),
        **scope, conversation_id=cid, history=rows, source_message_count=2)
    monkeypatch.setattr(main, "_BACKGROUND_SUMMARY_TOKENS", 1)
    monkeypatch.setattr(main, "_background_sleep_gap_detected", lambda **_kw: True)
    async def summarize(**_kwargs):
        await main.retire_conversation_source(cid, {"user": scope})
        return "Must not restore this summary"
    service = SimpleNamespace(user_config=SimpleNamespace(user_name="TestHuman"), summarize_background_chat_rollup=summarize)
    assert await main._run_background_rollup_for_conversation(conversation_id=cid, **scope,
        safe_payload={}, service=service) == "skipped_state_changed"
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert state["rolling_summary"] is None and state["rolling_summary_cursor_id"] is None
    assert state["rolling_summary_updated_at"]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["retired_st", "missing_db", "missing_anchor", "empty", "revoked"])
async def test_retired_unsaved_retry_processes_surviving_st_source(monkeypatch, missing):
    from fastapi import BackgroundTasks
    from unittest.mock import AsyncMock
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    dead = "integrity:deleted-retry" if missing == "retired_st" else "whatsapp:dm:fictional-retry"
    live = "integrity:live-retry"
    storage = main._get_storage_dir(main._CONFIG)
    for cid in (dead, live):
        rows = [{"role": "user", "content": f"Fictional message {i}", "source_conversation_index": i,
                 "received_at": "2020-01-01T12:00:00+00:00"} for i in range(2)]
        if cid == live or missing == "retired_st":
            conversation_sources.persist_sillytavern_history_snapshot(
                storage_dir=storage, **scope, conversation_id=cid, history=rows, source_message_count=2)
        main._write_conversation_state(cid, **scope, updates={"digest_cursor": 0,
            "last_memorize_at": datetime.now(UTC).isoformat()})
    dead_target = {"cursor": 9}
    if missing == "missing_anchor":
        dead_target["source_message_id"] = "fictional-missing-anchor"
        monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda *_a: None)
    failure = {"conversation_id": dead, "paused": True, "error": "Fictional interrupted work",
               "targets": {dead: dead_target, live: {"cursor": 1}}}
    main._write_conversation_state(dead, **scope, updates={"memorize_failure": failure})
    if missing == "retired_st":
        await main.retire_conversation_source(dead, {"user": scope})
    else:
        home = Path(main._CONFIG["hermes"]["home"])
        (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
            "fictional-retry": {"policy": "full", "memorize": True}}}}))
        if missing == "revoked":
            from tests.test_conversation_sources import _write_web_source_db
            web = home / "web_source.db"
            _write_web_source_db(web, messages=[{"msg_key": "fictional-revoked", "timestamp": 100,
                "chat_id": "fictional-retry@c.us", "from_id": "fictional-retry@c.us",
                "body": "Fictional revoked row", "revoked": True}])
            monkeypatch.setitem(main._CONFIG["hermes"], "whatsapp_web_source_db", str(web))
            dead_target.update(source_message_id="fictional-revoked", ts=100)
            main._write_conversation_state(dead, **scope, updates={"memorize_failure": failure})
            assert main._resolve_web_source_checkpoint(dead, "fictional-revoked") == 1
            assert conversation_sources.load_whatsapp_web_source_tail(conversation_id=dead,
                since_cursor=-1, recent_fallback_messages=0, soul_id=scope["soul_id"],
                hermes_home=home, web_source_db_path=web) == []
        if missing in ("missing_anchor", "empty"):
            original_tail = main._load_tail_for_source_conversation
            monkeypatch.setattr(main, "_load_tail_for_source_conversation",
                lambda original=original_tail, **kw: [] if kw["conversation_id"] == dead else original(**kw))
    assert not main._memorize_targets_complete(*scope.values(), failure["targets"])
    captured = []
    class Service(SavedBatchService):
        async def extract(self, **kwargs):
            captured.extend(json.loads(segment["raw_text"]) for segment in kwargs["segments"])
            return [{}]
    service = Service()
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kwargs: service)
    monkeypatch.setattr(main, "_run_consolidation_task", AsyncMock(return_value={"status": "skipped"}))
    tasks = BackgroundTasks()
    try:
        response = await main.retry_memorize(**scope, background_tasks=tasks)
        assert response.status_code == 202
        await tasks()
        assert len(captured) == 1 and [row["source_conversation_id"] for row in captured[0]] == [live]
        assert main._load_turn_state_and_soul_card(live, **scope)[0]["digest_cursor"] == 1
        assert main._paid_work_state(**scope)["memorize_failure"] is None
        if missing == "retired_st":
            assert main._sillytavern_source_deleted(dead, *scope.values())
        else:
            assert main._load_turn_state_and_soul_card(dead, **scope)[0]["digest_cursor"] == 0
            (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
                "fictional-retry": {"policy": "full", "memorize": True}}}}))
            restored = [{"role": "user", "content": "Restored fictional row", "source_conversation_id": dead,
                         "source_conversation_index": 9, "source_message_id": "fictional-restored", "ts_ms": 100000}]
            original_tail = main._load_tail_for_source_conversation
            monkeypatch.setattr(main, "_load_tail_for_source_conversation",
                lambda original=original_tail, **kw: restored if kw["conversation_id"] == dead else original(**kw))
            monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda *_a: 9)
            payload = main._saved_memorize_payload(dead, *scope.values())
            assert payload and any(row["content"] == "Restored fictional row" for row in payload["conversation"])
            assert not main._memorize_targets_complete(*scope.values(), {dead: dead_target})
    finally:
        if hasattr(service, "engine"):
            service.database.close()


@pytest.mark.parametrize("error_type, unavailable", [(FileNotFoundError, True), (OSError, False),
    (ValueError, False), (sqlite3.DatabaseError, False), (sqlite3.OperationalError, False),
    (sqlite3.ProgrammingError, False), (TypeError, False), (RuntimeError, False)])
@pytest.mark.parametrize("source", ["whatsapp:dm:fictional-boundary", "integrity:strict-source"])
def test_unavailable_wa_auto_primary_does_not_pause_other_clients(monkeypatch, caplog, error_type, unavailable, source):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    state = {"memorize_chat": True, "digest_cursor": 0, "last_memorize_at": "2020-01-01T00:00:00+00:00",
             "digest_cursor_source_message_id": "fictional-anchor", "digest_cursor_ts": 100}
    def raise_source_error(*_a, **_kw):
        raise error_type("Fictional unavailable source")
    monkeypatch.setattr(main, "_resolve_source_cursor", raise_source_error)
    if source.startswith("whatsapp:"):
        home = Path(main._CONFIG["hermes"]["home"])
        (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
            "fictional-boundary": {"policy": "full", "memorize": True}}}}))
    call = lambda: main._prepare_auto_memorize(source, *scope.values(), {}, state,
        [{"role": "user", "content": "Fictional payload", "source_conversation_index": 1}], dry_run=False)
    if source.startswith("whatsapp:") and unavailable:
        assert call() == (0, None)
        assert main._paid_work_state(**scope)["memorize_failure"] is None
        assert any(source in record.getMessage() and "Fictional unavailable source" in record.getMessage()
                   for record in caplog.records)
    else:
        with pytest.raises(error_type, match="Fictional unavailable"):
            call()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_unavailable_wa_retry_resumes_saved_phase_before_unsaved_discard(monkeypatch, fail):
    from fastapi import BackgroundTasks
    from unittest.mock import AsyncMock
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "whatsapp:dm:fictional-saved-retry"
    home = Path(main._CONFIG["hermes"]["home"])
    (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
        "fictional-saved-retry": {"policy": "full", "memorize": True}}}}))
    main._write_conversation_state(cid, **scope, updates={"digest_cursor": 0,
        "last_memorize_at": "2020-01-01T00:00:00+00:00", "memorize_failure": {
            "conversation_id": cid, "paused": True, "error": "Fictional interrupted review",
            "targets": {cid: {"cursor": 9}}}})
    main._write_conversation_state(cid, **scope, updates={"memorize_segment_work": {"fictional-saved": "review"}})
    engine = SavedBatchService.make_engine(scope)
    engine.database.resource_repo.create_resource(url="fictional-saved", modality="conversation",
        local_path="fictional-saved", caption=None, embedding=None, user_data=scope,
        segment_id="fictional-saved", conversation_id=cid)
    resumed = []
    async def review(state, context, **kw):
        failure = main._paid_work_state(**scope)["memorize_failure"]
        assert failure["targets"][cid]["cursor"] == 9
        assert failure["segment_work"] == {"fictional-saved": "review"}
        resumed.append(True)
        if fail:
            raise RuntimeError("Fictional review still failed")
        return state
    monkeypatch.setattr(engine, "_memorize_persist_and_index", review)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: engine)
    monkeypatch.setattr(main, "_run_consolidation_pipeline_once",
                        AsyncMock(return_value={"status": "skipped", "reason": "not_due"}))
    tasks = BackgroundTasks()
    try:
        assert (await main.retry_memorize(**scope, background_tasks=tasks))["status"] == "accepted"
        assert not resumed
        await tasks()
        assert resumed == [True]
        failure = main._paid_work_state(**scope)["memorize_failure"]
        if fail:
            assert failure["segment_work"] == {"fictional-saved": "review"}
            assert "Fictional review still failed" in failure["error"]
        else:
            assert failure is None
        assert main._load_turn_state_and_soul_card(cid, **scope)[0]["digest_cursor"] == 0
    finally:
        engine.database.close()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("error_type, unavailable", [(FileNotFoundError, True), (OSError, False),
    (ValueError, False), (sqlite3.DatabaseError, False), (sqlite3.OperationalError, False),
    (sqlite3.ProgrammingError, False), (TypeError, False), (RuntimeError, False)])
def test_unavailable_wa_cross_reads_preserve_surviving_chat(monkeypatch, caplog, error_type, unavailable, wrapped):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    dead, live = "whatsapp:dm:fictional-cross", "integrity:cross-survivor"
    home = Path(main._CONFIG["hermes"]["home"])
    (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
        "fictional-cross": {"policy": "full", "memorize": True}}}}))
    for cid in (dead, live):
        main._write_conversation_state(cid, **scope, updates={"digest_cursor": -1})
    rows = [{"role": "user", "content": "Surviving fictional context", "source_conversation_index": 0}]
    conversation_sources.persist_sillytavern_history_snapshot(storage_dir=main._get_storage_dir(main._CONFIG),
        **scope, conversation_id=live, history=rows, source_message_count=1)
    original = main._load_tail_for_source_conversation
    def load(**kw):
        if kw["conversation_id"] != dead:
            return original(**kw)
        error = error_type("Fictional unavailable source")
        if wrapped:
            raise HTTPException(status_code=409, detail="Fictional source unavailable") from error
        raise error
    monkeypatch.setattr(main, "_load_tail_for_source_conversation", load)
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        con.row_factory = sqlite3.Row
        for reader in (lambda: main._load_cross_memorize_tails_from_sources(con, **scope, strict=True),
                       lambda: main._load_cross_tail_from_sources(con, **scope)):
            caplog.clear()
            if unavailable:
                result = reader()
                assert (set(result) == {live} if isinstance(result, dict) else
                        [row["source_conversation_id"] for row in result] == [live])
                assert any(dead in record.getMessage() and "Fictional" in record.getMessage()
                           for record in caplog.records)
            else:
                with pytest.raises((error_type, HTTPException, RuntimeError)):
                    reader()


@pytest.mark.parametrize("source_id,anchor,index,ts_ms,target_ts,complete", [
    ("fictional-missing-anchor", None, 10, 100500, 100, False),
    ("fictional-missing-anchor", None, 10, 101000, 100, True),
    ("fictional-missing-anchor", None, 10, 101000, None, False),
    ("fictional-anchor", 9, 8, 101000, 100, False),
    ("fictional-anchor", 9, 10, 100500, 100, True),
    ("fictional-anchor", 9, None, None, 100, True),
    (None, None, 8, 101000, None, False),
    (None, None, 9, 101000, None, False),
    (None, None, 10, 100500, None, True),
])
def test_unavailable_wa_missing_anchor_target_keeps_whole_failed_second(
    monkeypatch, source_id, anchor, index, ts_ms, target_ts, complete,
):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "whatsapp:dm:fictional-target-second"
    main._write_conversation_state(cid, **scope, updates={"digest_cursor": 0,
        "last_memorize_at": "2020-01-01T00:00:00+00:00"})
    monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda *_a: anchor)
    monkeypatch.setattr(main, "_load_tail_for_source_conversation", lambda **_kw: [] if index is None else [
        {"source_conversation_index": index, "ts_ms": ts_ms, "content": "Fictional remaining row"}])
    targets = {cid: {"cursor": 9, "source_message_id": source_id, "ts": target_ts}}
    assert main._memorize_targets_complete(*scope.values(), targets) is complete
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["digest_cursor"] == 0


@pytest.mark.parametrize("missing", ["source", "row"])
@pytest.mark.parametrize("primary_gap", [False, True])
def test_unavailable_wa_frozen_prunes_missing_trigger_preserves_survivor(monkeypatch, missing, primary_gap):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    dead, live = "whatsapp:dm:fictional-frozen", "integrity:frozen-survivor"
    for cid in (dead, live):
        main._write_conversation_state(cid, **scope, updates={"digest_cursor": -1})
    original = main._resolve_source_cursor
    def resolve(cid, *args, **kw):
        if cid == dead:
            if missing == "source":
                raise FileNotFoundError("Fictional missing frozen source")
            return -1, None, True
        return original(cid, *args, **kw)
    monkeypatch.setattr(main, "_resolve_source_cursor", resolve)
    monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda *_a: None)
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 1)
    def gap(rows, *_a, **_kw):
        assert [row["source_conversation_id"] for row in rows] == [live]
        return primary_gap
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", gap)
    safe = {"user": scope, "conversation_id": dead, "_automatic_memorize": True,
            "conversation": [{"role": "user", "content": "Fictional retained words", "source_conversation_id": cid,
                              "source_conversation_index": 0, "memorize_chat": True} for cid in (dead, live)],
            "_final_cursors": {cid: {"cursor": 0, "memory_producing": True} for cid in (dead, live)}}
    background = "integrity:frozen-supporting"
    safe["conversation"].append({"role": "unknown", "content": "Fictional supporting gap", "memorize_chat": False,
                                 "source_conversation_id": background, "source_conversation_index": 0})
    safe["_final_cursors"][background] = {"cursor": 0, "memory_producing": False}
    assert main._prepare_frozen_memorize(safe, *scope.values()) is primary_gap
    assert {row["source_conversation_id"] for row in safe["conversation"]} == {live, background}
    assert set(safe["_final_cursors"]) == {live, background}
    assert main._load_turn_state_and_soul_card(dead, **scope)[0]["digest_cursor"] == -1


def test_unavailable_wa_primary_live_history_uses_timestamp_floor(monkeypatch, caplog):
    cid = "whatsapp:dm:fictional-live-floor"
    home = Path(main._CONFIG["hermes"]["home"])
    (home / "memu.json").write_text(json.dumps({"whatsapp": {"channels": {
        "fictional-live-floor": {"policy": "full", "memorize": True}}}}))
    def unavailable(*_a, **_kw):
        raise FileNotFoundError("Fictional primary unavailable")
    monkeypatch.setattr(main, "_resolve_source_cursor", unavailable)
    state = {"memorize_chat": True, "digest_cursor": 99, "digest_cursor_ts": 100,
             "last_memorize_at": "2020-01-01T00:00:00+00:00"}
    rows = [{"content": str(i), "ts_ms": i * 1000} for i in (99, 100, 101)]
    assert main._current_history_for_ai(cid, "TestOwner", "TestSoul", rows, state, is_live_turn=True) == rows[1:]
    assert any(cid in record.getMessage() and "Fictional primary unavailable" in record.getMessage()
               for record in caplog.records)
    with pytest.raises(FileNotFoundError):
        main._current_history_for_ai(cid, "TestOwner", "TestSoul", rows, state)


@pytest.mark.parametrize("error", [sqlite3.OperationalError("database is locked"),
    sqlite3.OperationalError("no such column: body"), ValueError("schema is outdated"),
    RuntimeError("reader bug"), TypeError("parser bug")])
@pytest.mark.parametrize("reader", ["live_primary", "live_background", "live_cursor", "http_wrapper"])
@pytest.mark.parametrize("live", [False, True])
def test_whatsapp_broken_read_live_fallback_keeps_memory_reads_strict(monkeypatch, caplog, error, reader, live):
    cid = "whatsapp:dm:fictional-broken-reader"
    def broken(*_a, **_kw):
        raise error
    if reader == "live_primary":
        monkeypatch.setattr(main, "_load_current_whatsapp_history_from_source", broken)
        call = lambda: main._prepare_current_whatsapp_history(conversation_id=cid, soul_id="TestSoul",
            raw_history=[{"content": "Fictional payload"}], active_since=None, load_source_history=True,
            external_message_id=None, is_live_turn=live, op="test")
    elif reader == "live_background":
        _background_whatsapp_policy("fictional-broken-reader")
        monkeypatch.setattr(main._cross_history, "_load_background_tail_from_source", broken)
        call = lambda: main._current_history_for_ai(cid, "TestOwner", "TestSoul",
            [{"content": "Fictional payload"}], {"memorize_chat": False}, is_live_turn=live)
    elif reader == "live_cursor":
        monkeypatch.setattr(main._cross_history, "_source_memorize_policy", lambda *_a: True)
        monkeypatch.setattr(main, "_resolve_source_cursor", broken)
        call = lambda: main._current_history_for_ai(cid, "TestOwner", "TestSoul",
            [{"content": "Fictional payload"}], _retrieve_state_row(), is_live_turn=live)
    else:
        monkeypatch.setattr(main._cross_history, "_load_tail_for_source_conversation", broken)
        call = lambda: main._load_tail_for_source_conversation(conversation_id=cid)
    fallback = (reader == "live_primary"
                or (reader == "live_background" and not isinstance(error, TypeError))
                or (reader == "live_cursor" and isinstance(error, (sqlite3.OperationalError, ValueError))))
    if live and fallback:
        assert [row["content"] for row in call()] == ["Fictional payload"]
        assert any(record.levelno == logging.ERROR and str(error) in record.getMessage()
                   and record.exc_info and record.exc_info[1] is error for record in caplog.records)
    else:
        with pytest.raises(type(error)) as raised:
            call()
        assert raised.value is error


@pytest.mark.parametrize("status", [400, 409])
@pytest.mark.parametrize("cause", [sqlite3.OperationalError("Fictional lock"), sqlite3.ProgrammingError("Fictional binding")])
def test_live_whatsapp_cursor_fallback_preserves_http_and_programming_error_rules(monkeypatch, status, cause):
    def broken(*_a, **_kw):
        raise HTTPException(status, "Fictional source read failure") from cause
    monkeypatch.setattr(main._cross_history, "_source_memorize_policy", lambda *_a: True)
    monkeypatch.setattr(main, "_resolve_source_cursor", broken)
    history = [{"content": "Fictional payload"}]
    call = lambda: main._current_history_for_ai("whatsapp:dm:fictional-wrapped", "TestOwner", "TestSoul",
                                              history, _retrieve_state_row(), is_live_turn=True)
    if status == 409 and isinstance(cause, sqlite3.OperationalError):
        assert call() == history
    else:
        with pytest.raises(HTTPException) as raised:
            call()
        assert raised.value.status_code == status and raised.value.__cause__ is cause


@pytest.mark.asyncio
async def test_retirement_requires_st_scope_and_never_rewrites_malformed_source():
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "integrity:malformed-retirement"
    main._write_conversation_state(cid, **scope, updates={"rolling_summary": "Keep existing context"})
    with pytest.raises(HTTPException) as invalid:
        await main.retire_conversation_source("whatsapp:dm:test", {"user": scope})
    assert invalid.value.status_code == 400
    with pytest.raises(HTTPException) as wrong_owner:
        await main.retire_conversation_source(cid, {"user": {**scope, "user_id": "OtherOwner"}})
    assert wrong_owner.value.status_code == 409
    source = {"storage_dir": main._get_storage_dir(main._CONFIG), **scope, "conversation_id": cid}
    path = conversation_sources._chat_snapshot_path(**source, source_label="sillytavern")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{malformed")
    with pytest.raises(HTTPException) as unreadable:
        await main.retire_conversation_source(cid, {"user": scope})
    assert unreadable.value.status_code == 409 and path.read_text() == "{malformed"
    assert not conversation_sources.sillytavern_source_deleted(**source)
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["rolling_summary"] == "Keep existing context"


def test_auto_consolidation_policy() -> None:
    policy = main._memorize_endpoint._auto_consolidation_enabled
    assert policy(force=False, cross_memorize=False)
    assert policy(force=True, cross_memorize=True)
    assert not policy(force=True, cross_memorize=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_retrieve_freezes_background_summaries_and_tails_across_await(monkeypatch, atomic):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid, other = "replika:foreground", "replika:cross"
    for source in (cid, other):
        main._write_conversation_state(source, **scope, updates={
            "memorize_chat": False, "rolling_summary": "OLD SUMMARY " + source,
        })
    svc = SimpleNamespace(user_config=SimpleNamespace(user_name="TestHuman"),
        list_active_dossiers=lambda _scope: [], build_dossier_index=lambda *_a, **_kw: "")
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _safe, **_kwargs: svc)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a: None)
    monkeypatch.setattr(main, "_load_background_rollup_tail", lambda **kw: [{
        "role": "unknown", "content": "FROZEN CURRENT TAIL", "source_conversation_index": 1}])
    monkeypatch.setattr(main, "_load_cross_tail_from_sources", lambda *_a, **_kw: [{
        "role": "unknown", "content": "FROZEN CROSS TAIL", "conversation_id": other}])
    reads, captured = [], {}
    reader = main._read_background_rolling_summaries_from_conversations
    def summaries(*args, **kwargs):
        reads.append(True)
        return reader(*args, **kwargs)
    monkeypatch.setattr(main, "_read_background_rolling_summaries_from_conversations", summaries)
    async def retrieve(safe, **kwargs):
        captured.update(safe)
        await asyncio.sleep(0)
        for source in (cid, other):
            main._write_conversation_state(source, **scope, updates={
                "rolling_summary": "NEW SUMMARY " + source, "rolling_summary_cursor_id": 99})
        return {"result": {}, "memory_cache": [], "intentions_active": []}
    monkeypatch.setattr(main, "_run_retrieve", retrieve)
    result = await main.conversation_retrieve(cid, {"user": scope, "message": "Fictional question",
        "build_atomic_snapshot": atomic, "build_turn_prompt": not atomic})
    prompt = result["atomic_snapshot_text" if atomic else "turn_user_prompt"]
    for text in ("OLD SUMMARY " + cid, "OLD SUMMARY " + other, "FROZEN CURRENT TAIL", "FROZEN CROSS TAIL"):
        assert text in prompt and text in json.dumps(captured["queries"])
    assert "NEW SUMMARY" not in prompt
    assert len(reads) == 1


@pytest.mark.parametrize("outcome", ["live_error", "strict_error", "rebased"])
def test_current_background_history_live_fallback_and_source_id_rebase(monkeypatch, outcome):
    cid = "whatsapp:dm:test-background"
    _background_whatsapp_policy("test-background")
    state = {"memorize_chat": False, "rolling_summary_cursor_id": 500,
        "rolling_summary_cursor_source_message_id": "stable-source-id", "rolling_summary_cursor_ts": 100,
        "import_state": None, "last_memorize_at": None}
    def resolve(conversation_id, cursor, source_id, source_ts, *args, **kwargs):
        assert conversation_id == cid
        assert (cursor, source_id, source_ts) == (500, "stable-source-id", 100)
        assert kwargs["rolling"] is True
        return 7, None
    monkeypatch.setattr(conversation_sources, "resolve_whatsapp_web_source_cursor", resolve)
    def source(**kwargs):
        assert kwargs["rolling_summary_cursor_id"] == 7
        if outcome != "rebased":
            raise FileNotFoundError("Fictional unavailable source")
        return [{"role": "unknown", "content": "Rebased tail", "source_message_id": "new-id",
                 "source_conversation_index": 1}]
    monkeypatch.setattr(main, "_load_background_rollup_tail", source)
    payload = [{"content": f"payload-{i}", "ts_ms": 90_000 if i == 0 else 100_000 + i * 1000}
               for i in range(12)]
    if outcome == "strict_error":
        with pytest.raises(FileNotFoundError, match="Fictional unavailable"):
            main._current_history_for_ai(cid, "TestOwner", "TestSoul", payload, state)
    else:
        rows = main._current_history_for_ai(cid, "TestOwner", "TestSoul", payload, state, is_live_turn=True)
        assert [row["content"] for row in rows] == (
            ["Rebased tail"] if outcome == "rebased" else [f"payload-{i}" for i in range(4, 12)])
        if outcome == "rebased":
            assert rows[0]["source_message_id"] == "new-id" and rows[0]["source_conversation_index"] == 1


@pytest.mark.parametrize("rolling,digest,expected", [
    ((1, None), (3, None), (3, None, True)),
    ((5, None), (3, None), (5, None, True)),
    ((0, 300), (3, None), (3, 300, True)),
    ((5, None), (-1, 400), (5, 400, True)),
    ((0, 300), (-1, 400), (0, 400, True)),
])
def test_background_boundary_rebases_both_whatsapp_checkpoints(monkeypatch, rolling, digest, expected):
    state = {"rolling_summary_cursor_id": 900, "rolling_summary_cursor_source_message_id": "roll-id",
        "rolling_summary_cursor_ts": 300, "digest_cursor": 800, "digest_cursor_source_message_id": "digest-id",
        "digest_cursor_ts": 400, "last_memorize_at": "2026-01-01T00:00:00Z"}
    calls = []
    def resolve(cid, cursor, source_id, ts, *_a, **kw):
        calls.append((cursor, source_id, ts, kw["rolling"]))
        return rolling if source_id == "roll-id" else digest
    monkeypatch.setattr(conversation_sources, "resolve_whatsapp_web_source_cursor", resolve)
    assert main._cross_history._resolve_background_cursor("whatsapp:dm:fictional@lid", state) == expected
    assert calls == [(900, "roll-id", 300, True), (800, "digest-id", 400, False)]
    assert state["digest_cursor"] == 800 and state["rolling_summary_cursor_id"] == 900


@pytest.mark.parametrize("source", ["replika", "whatsapp"])
def test_live_background_source_failure_honors_memorize_boundary(monkeypatch, source):
    cid = "replika:background-fallback" if source == "replika" else "whatsapp:dm:test-background"
    if source == "whatsapp":
        _background_whatsapp_policy("test-background")
        monkeypatch.setattr(conversation_sources, "resolve_whatsapp_web_source_cursor", lambda _cid, cursor, *_a, **_kw: (cursor, None))
    main._write_conversation_state(cid, user_id="TestOwner", soul_id="TestSoul", updates={
        "memorize_chat": False, "digest_cursor": 1, "last_memorize_at": "2026-01-01T00:00:00Z",
        "rolling_summary_cursor_id": 0,
        **({"digest_cursor_source_message_id": "digest-id", "digest_cursor_ts": 200,
            "rolling_summary_cursor_source_message_id": "roll-id", "rolling_summary_cursor_ts": 100}
           if source == "whatsapp" else {})})
    state = main._load_turn_state_and_soul_card(cid, user_id="TestOwner", soul_id="TestSoul")[0]
    def unavailable(**_kw):
        raise FileNotFoundError("Fictional source unavailable")
    monkeypatch.setattr(main, "_load_background_rollup_tail", unavailable)
    rows = [{"role": "user", "content": str(ts), "ts_ms": ts * 1000} for ts in (150, 201, 202)]
    result = main._current_history_for_ai(cid, "TestOwner", "TestSoul", rows, state, is_live_turn=True)
    assert [row["content"] for row in result] == (["202"] if source == "replika" else ["201", "202"])


@pytest.mark.asyncio
async def test_apimw_removes_current_external_message_after_background_reload(monkeypatch):
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_a: True)
    monkeypatch.setattr(main, "_mark_apimw_inflight", lambda *_a: True)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: AnchorService())
    state = {"memorize_chat": False, "rolling_summary_cursor_id": 2,
        "rolling_summary_cursor_source_message_id": None, "rolling_summary_cursor_ts": None, "import_state": None,
        "last_memorize_at": None}
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda *_a, **_kw: (state, None, None))
    monkeypatch.setattr(main, "_load_background_rollup_tail", lambda **kw: [
        {"content": "Older tail", "source_message_id": "10", "source_conversation_index": 3},
        {"content": "Current locator", "source_message_id": "1", "source_conversation_index": 4},
        {"content": "Current locator", "source_message_id": "chat_1", "source_conversation_index": 5},
        {"content": "Earlier group input", "source_message_id": "true_chat_10_1", "source_conversation_index": 6},
        {"content": "Earlier chat input", "source_message_id": "false_1_10_me", "source_conversation_index": 7},
        {"content": "Current locator", "source_message_id": "true_chat_1_me", "source_conversation_index": 8}])
    captured = []
    async def apimw(*args, **kwargs):
        captured.extend(kwargs["current_history"])
    monkeypatch.setattr(main, "_run_apimw", apimw)
    before = set(main._BACKGROUND_TASKS)
    assert main._turn_launch_apimw("replika:background-apimw", "TestOwner", "TestSoul",
        {"external_message_id": "1", "message": "Current locator", "is_live_turn": True}, []) == "started"
    await asyncio.gather(*(main._BACKGROUND_TASKS - before))
    assert [row["source_message_id"] for row in captured] == ["10", "true_chat_10_1", "false_1_10_me"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("sql_import", [False, True])
@pytest.mark.parametrize("batch_owned", [False, True])
async def test_historical_memorize_publishes_only_import_state(tmp_path, monkeypatch, fail, sql_import, batch_owned):
    from fastapi import BackgroundTasks
    from app.db import sqlite_connect, sqlite_ensure_conversation_state_schema
    from app.services import state as state_module, soul_state
    path = tmp_path / "test.db"
    with sqlite_connect(path) as con:
        sqlite_ensure_conversation_state_schema(con)
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "import:dm:test-history" if sql_import else "replika:test-history"
    def write(cid, **kwargs):
        return state_module.write_conversation_state(cid, sqlite_current_path=lambda *_: path, **kwargs)
    write(cid, **scope, updates={
        "pending_segment_ids": ["ordinary"], "digest_cursor": 10,
        "last_memorize_at": "2026-01-01T00:00:00+00:00",
        "memorize_failure": {"conversation_id": cid, "paused": False, "error": "Ordinary interrupted",
                             "targets": {cid: {"cursor": 11, "memory_producing": True}}},
        "import_state": {"history_end_index": 6 if sql_import else 2, "memorize_cursor": 0 if sql_import else -1,
                         "pending_segment_ids": [], "stage": "memorize", "error": None},
    })
    def load(cid, **kwargs):
        with sqlite_connect(path) as con:
            con.row_factory = sqlite3.Row
            state = state_module.conversation_state_from_row(state_module.conversation_state_row(con, cid, **kwargs))
        return state, None, None
    with sqlite_connect(path) as con:
        con.row_factory = sqlite3.Row
        before = soul_state.read(con)
    paths = []
    class Service(SavedBatchService):
        async def extract(self, **kwargs):
            assert kwargs["enforce_input_budget"] is True
            paths.extend(Path(row["local_path"]) for row in kwargs["segments"])
            if sql_import:
                stored = json.loads(paths[0].read_text())
                assert [row["source_conversation_index"] for row in stored] == [1, 5]
                assert [row["source_day"] for row in stored] == ["2025-01-01", "2024-01-01"]
                assert all(row["app_label"] == "Replika" for row in stored)
            assert kwargs["memory_retrieve_history"] is None and kwargs["memory_prior_context"] is None
            with pytest.raises(HTTPException):
                main._require_soul_active(scope["user_id"], scope["soul_id"])
            if fail:
                raise RuntimeError("Import extraction failed")
            return [{"pending_segment_ids": [row["segment"]["segment_id"]]} for row in kwargs["segments"]]
    monkeypatch.setattr(main, "_write_conversation_state", write)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", load)
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_: path)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_, **_kwargs: Service())
    monkeypatch.setattr(main, "_run_consolidation_task", lambda *_a, **_kw: pytest.fail("no normal schedule during import"))
    key = main._memorize_lock_key(scope["user_id"], scope["soul_id"])
    if batch_owned:
        main._FORCED_MEMORIZE_INFLIGHT[key] = True
    with pytest.raises(HTTPException):
        main._require_soul_active(scope["user_id"], scope["soul_id"])
    tasks = BackgroundTasks()
    response = await main._memorize_owned({
        "user": scope, "conversation_id": cid,
        "conversation": ([
            {"role": "user", "content": "Earlier", "source_conversation_index": 1, "historical": True,
             "app_label": "Replika", "source_day": "2025-01-01"},
            {"role": "user", "content": "Current stays ordinary", "source_conversation_index": 3, "historical": False},
            {"role": "assistant", "content": "Old reply", "source_conversation_index": 5, "historical": True,
             "app_label": "Replika", "source_day": "2024-01-01"},
        ] if sql_import else [{"role": "user", "content": "Earlier"},
                              {"role": "assistant", "content": "Old reply"}]),
    }, tasks, True, historical=True, retry=True, admitted=batch_owned, batch_owned=batch_owned)
    assert response.status_code == 202
    if fail:
        with pytest.raises(RuntimeError, match="Import extraction failed"):
            await tasks()
    else:
        await tasks()
    if batch_owned:
        assert main._FORCED_MEMORIZE_INFLIGHT[key] is True
        await main._finish_memorize_claim(key, not fail)
    assert key not in main._FORCED_MEMORIZE_INFLIGHT
    state = load(cid, **scope)[0]
    assert state["pending_segment_ids"] == ["ordinary"] and state["digest_cursor"] == 10
    record = state["import_state"]
    assert record["memorize_cursor"] == ((0 if sql_import else -1) if fail else (5 if sql_import else 1))
    assert record["pending_segment_ids"] == ([] if fail else [f"{cid}:0-1"])
    assert bool(record["error"]) is fail
    assert paths and all(path.is_file() for path in paths) is not fail
    with pytest.raises(HTTPException):
        main._require_soul_active(scope["user_id"], scope["soul_id"])
    with sqlite_connect(path) as con:
        con.row_factory = sqlite3.Row
        assert soul_state.read(con) == before


@pytest.mark.asyncio
async def test_run_memorize_segments_preserves_pending_ids_on_extraction_failure(monkeypatch: pytest.MonkeyPatch, tmp_path):
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()

    class _FailingService(SavedBatchService):
        async def extract(self, **_kwargs):
            raise RuntimeError("boom")

    user_id = "u"
    soul_id = "s"
    conversation_id = "cid-1"
    key = main._memorize_lock_key(user_id, soul_id)
    main._MEMORIZE_PROGRESS.pop(key, None)
    main._MEMORIZE_CANCEL.discard(key)

    state_row: dict[str, Any] = {
        "pending_segment_ids": ["cid-1:0-1"],
        "digest_cursor": 0,
    }

    def fake_load_turn_state_and_soul_card(*_args, **_kwargs):
        return dict(state_row), None, None

    def fake_write_conversation_state(_cid: str, *, updates: dict[str, Any], **_kwargs):
        if "pending_segment_ids" in updates:
            state_row["pending_segment_ids"] = list(updates.get("pending_segment_ids") or [])
        if "digest_cursor" in updates:
            state_row["digest_cursor"] = int(updates["digest_cursor"])
        if "memorize_failure" in updates:
            state_row["memorize_failure"] = updates["memorize_failure"]
        return dict(state_row), tmp_path / "Echo.db"

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load_turn_state_and_soul_card)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write_conversation_state)

    with pytest.raises(RuntimeError):
        await main._run_memorize_segments(
            memorize_segments=main._memorize_endpoint._offset_memorize_segments(
                [("/tmp/day.json", [{"role": "user", "content": "x"}], 0, 0)],
                start=0,
            ),
            svc=_FailingService(),
            scope={"user_id": user_id, "soul_id": soul_id},
            conversation_id=conversation_id,
            soul_id=soul_id,
            uid=user_id,
            processed_cursor=-1,
            safe={},
            resource_url="/tmp/day.json",
            chat_key=None,
            merged_len=1,
            force=False,
            sleep_stats=None,
            segments_dir=segments_dir,
        )

    assert list(segments_dir.glob("*.json")) == []
    # Prior runs' pending ids must survive a failed extraction; wiping them
    # permanently orphans already-extracted segments from consolidation.
    assert state_row["pending_segment_ids"] == ["cid-1:0-1"]
    row = main._MEMORIZE_PROGRESS.get(key) or {}
    assert row.get("active") is False
    assert row.get("last_result") == "failure"


@pytest.mark.asyncio
async def test_run_memorize_segments_ignores_cancel_after_batch_extraction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()

    user_id = "u"
    soul_id = "s"
    conversation_id = "cid-1"
    key = main._memorize_lock_key(user_id, soul_id)
    main._MEMORIZE_PROGRESS.pop(key, None)
    main._MEMORIZE_CANCEL.discard(key)

    class _FakeService(SavedBatchService):
        async def extract(self, **kwargs):
            main._MEMORIZE_CANCEL.add(key)
            return [
                {"pending_segment_ids": ["cid-1:0-0"]},
                {"pending_segment_ids": ["cid-1:1-1"]},
            ][: len(kwargs["segments"])]

    state_row: dict[str, Any] = {
        "pending_segment_ids": [],
        "digest_cursor": -1,
        "last_memorize_at": None,
    }

    def fake_load_turn_state_and_soul_card(*_args, **_kwargs):
        return dict(state_row), None, None

    def fake_write_conversation_state(_cid: str, *, updates: dict[str, Any], **_kwargs):
        if "digest_cursor" in updates:
            state_row["digest_cursor"] = int(updates["digest_cursor"])
        if "last_memorize_at" in updates:
            state_row["last_memorize_at"] = updates["last_memorize_at"]
        if "append_pending_segment_ids" in updates:
            state_row["pending_segment_ids"] = list(dict.fromkeys(state_row["pending_segment_ids"] + updates["append_pending_segment_ids"]))
        if "memorize_failure" in updates:
            state_row["memorize_failure"] = updates["memorize_failure"]
        return dict(state_row), tmp_path / "Echo.db"

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load_turn_state_and_soul_card)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write_conversation_state)

    await main._run_memorize_segments(
        memorize_segments=main._memorize_endpoint._offset_memorize_segments(
            [
                ("/tmp/day.json", [{"role": "user", "content": "first"}], 0, 0),
                ("/tmp/day.json", [{"role": "user", "content": "second"}], 1, 1),
            ],
            start=0,
        ),
        svc=_FakeService(),
        scope={"user_id": user_id, "soul_id": soul_id},
        conversation_id=conversation_id,
        soul_id=soul_id,
        uid=user_id,
        processed_cursor=-1,
        safe={},
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=2,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
    )

    assert state_row["digest_cursor"] == 1
    assert state_row["pending_segment_ids"] == ["cid-1:0-0", "cid-1:1-1"]
    assert key not in main._MEMORIZE_CANCEL


@pytest.mark.asyncio
@pytest.mark.parametrize(("producing", "saved_cursor"), [(False, -1), (True, -1), (True, 15)])
async def test_run_memorize_segments_publishes_only_captured_producing_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    producing: bool,
    saved_cursor: int,
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()

    class _FakeService(SavedBatchService):
        async def extract(self, **_kwargs):
            return [{"pending_segment_ids": ["trigger:0-1"]}]

    state_rows: dict[str, dict[str, Any]] = {
        "trigger": {
            "memorize_chat": True,
            "digest_cursor": -1,
            "pending_segment_ids": [],
        },
        "whatsapp:dm:bg-chat": {
            "memorize_chat": producing,
            "digest_cursor": saved_cursor,
            "digest_cursor_source_message_id": f"message-{saved_cursor}" if saved_cursor >= 0 else None,
            "digest_cursor_ts": saved_cursor if saved_cursor >= 0 else None,
            "rolling_summary": "old rolled summary",
            "rolling_summary_cursor_id": 11,
            "rolling_summary_cursor_source_message_id": None,
            "rolling_summary_cursor_ts": None,
            "rolling_summary_updated_at": "2026-05-01T00:00:00+00:00",
        },
    }
    writes: list[tuple[str, dict[str, Any]]] = []

    def fake_load_turn_state_and_soul_card(cid: str, **_kwargs):
        return dict(state_rows.get(cid, {})), None, tmp_path / "Echo.db"

    def fake_write_conversation_state(cid: str, *, updates: dict[str, Any], **_kwargs):
        writes.append((cid, dict(updates)))
        state_rows.setdefault(cid, {}).update(updates)
        return dict(state_rows[cid]), tmp_path / "Echo.db"

    for cid, initial in state_rows.items():
        main._write_conversation_state(cid, user_id="u", soul_id="s", updates=initial)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load_turn_state_and_soul_card)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write_conversation_state)
    monkeypatch.setattr(
        main,
        "_resolve_web_source_checkpoint",
        lambda _cid, source_id: int(source_id.rsplit("-", 1)[1]) if source_id else None,
    )

    await main._run_memorize_segments(
        memorize_segments=[
            (
                "/tmp/day.json",
                [
                    {
                        "role": "user",
                        "content": "new primary",
                        "memorize_chat": True,
                        "source_conversation_id": "trigger",
                        "source_conversation_index": 0,
                    },
                    {
                        "role": "user",
                        "content": "new background",
                        "memorize_chat": producing,
                        "source_conversation_id": "whatsapp:dm:bg-chat",
                        "source_conversation_index": 12,
                    },
                ],
                0,
                1,
                (0, 1),
            )
        ],
        svc=_FakeService(),
        scope={"user_id": "u", "soul_id": "s"},
        conversation_id="trigger",
        soul_id="s",
        uid="u",
        processed_cursor=-1,
        safe={
            "_background_rolling_summaries": {
                "whatsapp:dm:bg-chat": {
                    "summary": "old rolled summary",
                    "updated_at": "2026-05-01T00:00:00+00:00",
                    "source_label": "whatsapp:dm",
                }
            }
        },
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=2,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
        cross_memorize=True,
        final_cursors={
            "trigger": {"cursor": 0, "memory_producing": True},
            "whatsapp:dm:bg-chat": {
                "cursor": 12,
                "source_message_id": "message-12",
                "ts": 100,
                "memory_producing": producing,
            },
        },
    )

    cursor_writes = [updates for cid, updates in writes
                     if cid == "whatsapp:dm:bg-chat" and "digest_cursor" in updates]
    if producing and saved_cursor < 12:
        assert len(cursor_writes) == 1
        assert cursor_writes[0]["digest_cursor"] == 12
        assert cursor_writes[0]["digest_cursor_source_message_id"] == "message-12"
        assert cursor_writes[0]["digest_cursor_ts"] == 100
    else:
        assert cursor_writes == []
        assert state_rows["whatsapp:dm:bg-chat"]["digest_cursor"] == saved_cursor
    trigger_writes = [updates for cid, updates in writes if cid == "trigger" and "digest_cursor" in updates]
    assert trigger_writes[-1]["digest_cursor_source_message_id"] is None
    assert trigger_writes[-1]["digest_cursor_ts"] is None
    assert not any(key.startswith("rolling_summary") for _cid, updates in writes for key in updates)


@pytest.mark.asyncio
async def test_run_memorize_segments_without_captured_summaries_has_no_background_context_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    captured_segments: list[dict[str, Any]] = []

    class _FakeService(SavedBatchService):
        async def extract(self, *, segments: list[dict[str, Any]], **_kwargs):
            captured_segments.extend(segments)
            return [{"pending_segment_ids": ["trigger:0-1"]}]

    state_rows: dict[str, dict[str, Any]] = {
        "trigger": {
            "memorize_chat": True,
            "digest_cursor": -1,
            "pending_segment_ids": [],
        },
        "whatsapp:dm:bg-chat": {
            "memorize_chat": False,
            "digest_cursor": -1,
            "rolling_summary": None,
            "rolling_summary_cursor_id": None,
            "rolling_summary_updated_at": None,
        },
    }

    def fake_load_turn_state_and_soul_card(cid: str, **_kwargs):
        return dict(state_rows.get(cid, {})), None, tmp_path / "Echo.db"

    def fake_write_conversation_state(cid: str, *, updates: dict[str, Any], **_kwargs):
        state_rows.setdefault(cid, {}).update(updates)
        return dict(state_rows[cid]), tmp_path / "Echo.db"

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load_turn_state_and_soul_card)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write_conversation_state)

    await main._run_memorize_segments(
        memorize_segments=[
            (
                "/tmp/day.json",
                [
                    {
                        "role": "user",
                        "content": "new primary",
                        "memorize_chat": True,
                        "source_conversation_id": "trigger",
                        "source_conversation_index": 0,
                    },
                    {
                        "role": "user",
                        "content": "fresh background",
                        "memorize_chat": False,
                        "source_conversation_id": "whatsapp:dm:bg-chat",
                        "source_conversation_index": 12,
                    },
                ],
                0,
                1,
                (0, 1),
            )
        ],
        svc=_FakeService(),
        scope={"user_id": "u", "soul_id": "s"},
        conversation_id="trigger",
        soul_id="s",
        uid="u",
        processed_cursor=-1,
        safe={},
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=2,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
        cross_memorize=True,
    )

    assert captured_segments
    assert captured_segments[0]["segment"]["segment_background_context_rows"] == []


@pytest.mark.asyncio
async def test_context_only_segment_preserves_background_context_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    captured_paths: list[Path] = []
    captured_payloads: list[dict[str, Any]] = []
    recorded_calls: list[dict[str, Any]] = []
    state_rows = {
        "trigger": {
            "memorize_chat": True,
            "digest_cursor": -1,
            "pending_segment_ids": ["trigger:old"],
        },
        "background": {
            "memorize_chat": False,
            "rolling_summary": "durable background context",
            "rolling_summary_cursor_id": 2,
        }
    }

    class _FakeService(SavedBatchService):
        async def extract(self, *, segments: list[dict[str, Any]], **_kwargs):
            captured_paths.extend(Path(segment["resource_url"]) for segment in segments)
            captured_payloads.extend(segment["segment"] for segment in segments)
            return [
                {
                    "resources": [],
                    "items": [],
                    "categories": [],
                    "relations": [],
                    "pending_segment_ids": [],
                }
            ]

    def fake_load_turn_state_and_soul_card(cid: str, **_kwargs):
        return dict(state_rows.get(cid, {})), None, tmp_path / "TestSoul.db"

    def fake_write_conversation_state(cid: str, *, updates: dict[str, Any], **_kwargs):
        state_rows.setdefault(cid, {}).update(updates)
        return dict(state_rows[cid]), tmp_path / "TestSoul.db"

    async def fake_consolidation_task(*_args, **_kwargs):
        return {"status": "skip"}

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load_turn_state_and_soul_card)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write_conversation_state)
    monkeypatch.setattr(main, "_run_consolidation_task", fake_consolidation_task)
    monkeypatch.setattr(
        main,
        "_record_call",
        lambda _name, _payload, *, ok, info: recorded_calls.append({"ok": ok, **info}),
    )

    await main._run_memorize_segments(
        memorize_segments=[
            (
                "/tmp/day.json",
                [
                    {
                        "role": "user",
                        "content": "background context",
                        "memorize_chat": False,
                        "source_conversation_id": "background",
                        "source_conversation_index": 4,
                    }
                ],
                0,
                0,
                None,
            )
        ],
        svc=_FakeService(),
        scope={"user_id": "test-user", "soul_id": "TestSoul"},
        conversation_id="trigger",
        soul_id="TestSoul",
        uid="test-user",
        processed_cursor=-1,
        safe={
            "_background_rolling_summaries": {
                "background": {"summary": "durable background context", "source_label": "background"}
            }
        },
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=1,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
        cross_memorize=True,
        final_cursors={"background": {"cursor": 4, "memory_producing": False}},
    )

    assert captured_paths and all(not path.exists() for path in captured_paths)
    assert captured_payloads == [
        {
            "message_indices": [0],
            "segment_background_context_rows": [
                {
                    "summary": "durable background context",
                    "source_label": "background",
                    "source_conversation_id": "background",
                    "rolled_up": True,
                }
            ],
            "context_only": True,
        }
    ]
    assert recorded_calls[-1]["pendingSegmentRetryOnly"] is True


@pytest.mark.asyncio
async def test_non_cross_context_only_preserves_digest_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    state = {
        "memorize_chat": True,
        "digest_cursor": 2,
        "last_memorize_at": "before",
        "pending_segment_ids": [],
    }

    class _FakeService(SavedBatchService):
        async def extract(self, **_kwargs):
            return [{"pending_segment_ids": []}]

    def fake_load(*_args, **_kwargs):
        return dict(state), None, tmp_path / "TestSoul.db"

    def fake_write(_cid: str, *, updates: dict[str, Any], **_kwargs):
        state.update(updates)
        return dict(state), tmp_path / "TestSoul.db"

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write)

    await main._run_memorize_segments(
        memorize_segments=[
            (
                "/tmp/day.json",
                [{"role": "user", "content": "listen", "memorize_chat": False}],
                3,
                3,
                None,
            )
        ],
        svc=_FakeService(),
        scope={"user_id": "test-user", "soul_id": "TestSoul"},
        conversation_id="test-chat",
        soul_id="TestSoul",
        uid="test-user",
        processed_cursor=2,
        safe={},
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=1,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
    )

    assert state["digest_cursor"] == 2
    assert state["last_memorize_at"] == "before"
    assert list(segments_dir.glob("*.json")) == []


@pytest.mark.asyncio
async def test_context_only_web_checkpoint_ignores_live_policy_reread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    segments_dir = tmp_path / "segments"
    segments_dir.mkdir()
    writes: list[tuple[str, dict[str, Any]]] = []

    class _FakeService(SavedBatchService):
        async def extract(self, **_kwargs):
            return [{"pending_segment_ids": []}]

    def fake_load(cid: str, **_kwargs):
        if cid == "background":
            return {
                "memorize_chat": True,
                "digest_cursor": 2,
                "rolling_summary_cursor_id": 5,
                "rolling_summary_cursor_source_message_id": "message-5",
                "last_memorize_at": "before",
            }, None, tmp_path / "TestSoul.db"
        return {"pending_segment_ids": []}, None, tmp_path / "TestSoul.db"

    def fake_write(cid: str, *, updates: dict[str, Any], **_kwargs):
        writes.append((cid, dict(updates)))
        return dict(updates), tmp_path / "TestSoul.db"

    initial = fake_load("background")[0]
    initial["rolling_summary_cursor_ts"] = 5
    main._write_conversation_state("background", user_id="test-user", soul_id="TestSoul", updates=initial)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fake_load)
    monkeypatch.setattr(main, "_write_conversation_state", fake_write)
    monkeypatch.setattr(main, "_resolve_web_source_checkpoint", lambda _cid, source_id: int(source_id.rsplit("-", 1)[1]))

    await main._run_memorize_segments(
        memorize_segments=[
            (
                "/tmp/day.json",
                [{"role": "user", "content": "remember", "memorize_chat": True,
                  "source_conversation_id": "trigger", "source_conversation_index": 0},
                 {"role": "user", "content": "listen", "memorize_chat": False,
                  "source_conversation_id": "background", "source_conversation_index": 4}],
                0,
                4,
                (0, 0),
            )
        ],
        svc=_FakeService(),
        scope={"user_id": "test-user", "soul_id": "TestSoul"},
        conversation_id="trigger",
        soul_id="TestSoul",
        uid="test-user",
        processed_cursor=-1,
        safe={},
        resource_url="/tmp/day.json",
        chat_key=None,
        merged_len=2,
        force=False,
        sleep_stats=None,
        segments_dir=segments_dir,
        cross_memorize=True,
        final_cursors={
            "background": {
                "cursor": 4,
                "source_message_id": "message-4",
                "ts": 4,
                "memory_producing": False,
            }
        },
    )

    assert any(cid == "trigger" and updates.get("append_pending_segment_ids") for cid, updates in writes)
    assert not any(cid == "background" and "digest_cursor" in updates for cid, updates in writes)


def test_timeline_endpoint_returns_entity_edges(monkeypatch: pytest.MonkeyPatch):
    class _EntityRepo:
        def list_all(self, where=None):
            return [SimpleNamespace(id="ent_1", name="Marcos", entity_type="person", normalized="marcos")]

    class _TripleRepo:
        def __init__(self) -> None:
            self.captured_as_of = None

        def get_edges_from(self, *_args, **kwargs):
            self.captured_as_of = kwargs.get("as_of")
            return [
                SimpleNamespace(
                    id="edge_1",
                    subject_id="ent_1",
                    subject_kind="entity",
                    predicate="parallels",
                    object_id="mem_1",
                    object_kind="memory",
                    valid_from=datetime(2026, 4, 18, 8, 0, tzinfo=UTC),
                    valid_to=None,
                    confidence=0.9,
                    source_memory_id="mem_1",
                )
            ]

        def get_edges_to(self, *_args, **kwargs):
            self.captured_as_of = kwargs.get("as_of")
            return []

    class _MemoryRepo:
        def get_item(self, item_id: str):
            if item_id != "mem_1":
                return None
            return SimpleNamespace(
                id="mem_1",
                memory_type="knowledge",
                summary="Marcos values continuity.",
                happened_at=datetime(2026, 4, 18, 7, 0, tzinfo=UTC),
            )

    triple_repo = _TripleRepo()
    fake_db = SimpleNamespace(entity_repo=_EntityRepo(), triple_repo=triple_repo, memory_item_repo=_MemoryRepo())
    fake_svc = SimpleNamespace(database=fake_db)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: fake_svc)

    out = asyncio.run(
        main.timeline(
            entity="Marcos",
            user_id="u",
            soul_id="s",
            as_of="2026-04-18T12:00:00Z",
        )
    )

    assert out["ok"] is True
    assert out["entity"]["id"] == "ent_1"
    assert out["count"] == 1
    assert out["timeline"][0]["predicate"] == "parallels"
    assert out["timeline"][0]["memory"]["id"] == "mem_1"
    assert triple_repo.captured_as_of is not None


def test_memory_graph_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        def graph_recent(self, *, where, limit):
            calls["where"] = where
            calls["limit"] = limit
            return {"nodes": [], "edges": [], "limit": limit, "count": 0}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(_route_endpoint("memory_graph")(user_id="u", soul_id="s", limit=25))

    assert out["limit"] == 25
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}


def test_memory_graph_item_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        def graph_memory(self, item_id, *, where, include_ignored_mentions):
            calls["item_id"] = item_id
            calls["where"] = where
            calls["ignored"] = include_ignored_mentions
            return {"id": item_id}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(_route_endpoint("memory_graph_item")(item_id="memory:m1", user_id="u", soul_id="s"))

    assert out == {"id": "memory:m1"}
    assert calls["ignored"] is False
    asyncio.run(_route_endpoint("memory_graph_item")("memory:m1", "u", "s", include_ignored_mentions=True))
    assert calls["ignored"] is True
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}


def test_atomic_create_memory_endpoint_preserves_text_and_scope(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        async def graph_create_manual_memory(self, text, *, where, day):
            calls["text"] = text
            calls["where"] = where
            return {"id": "memory:m1", "summary": text}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)
    exact_text = "  Human-authored memory.\n"

    out = asyncio.run(
        main.atomic_create_memory(
            main.AtomicManualMemoryRequest(user_id=" user ", soul_id=" soul ", text=exact_text)
        )
    )

    assert out == {"id": "memory:m1", "summary": exact_text}
    assert calls == {
        "payload": {"user": {"user_id": "user", "soul_id": "soul"}},
        "text": exact_text,
        "where": {"user_id": "user", "soul_id": "soul"},
    }


def test_atomic_create_memory_endpoint_rejects_empty_text(monkeypatch: pytest.MonkeyPatch):
    class _Svc:
        async def graph_create_manual_memory(self, _text, *, where, day):
            raise ValueError("text is required")

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: _Svc())

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            main.atomic_create_memory(
                main.AtomicManualMemoryRequest(user_id="u", soul_id="s", text="   ")
            )
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "text is required"


def test_memory_graph_category_detail_includes_summary_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    path = tmp_path / "soul.db"
    con = main._sqlite_connect(path)
    main._soul_state.ensure_schema(con)
    con.execute("UPDATE soul_state SET summaries_revision = 4")
    con.commit()
    con.close()

    service = SimpleNamespace(
        graph_memory=lambda _item_id, **_: {"id": "category:c1", "summary": "shown"}
    )
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _uid, _sid: path)

    out = asyncio.run(_route_endpoint("memory_graph_item")(item_id="category:c1", user_id="u", soul_id="s"))

    assert out["summaries_revision"] == 4


def test_memory_graph_item_update_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        async def graph_update_memory_summary(
            self, item_id, *, summary, day, memory_type, source_role, source_entity_id,
            where, edited_by, approved, expected_summary
        ):
            calls["item_id"] = item_id
            calls["summary"] = summary
            calls["where"] = where
            calls["edited_by"] = edited_by
            calls["approved"] = approved
            calls["expected_summary"] = expected_summary
            return {"id": item_id, "summary": summary}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(
        _route_endpoint("memory_graph_item_update")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            payload={
                "summary": "new",
                "displayed_summary": "old",
                "edited_by": "surfer",
                "approved": True,
            },
        )
    )

    assert out == {"id": "memory:m1", "summary": "new"}
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}
    assert calls["edited_by"] == "surfer"
    assert calls["approved"] is True
    assert calls["expected_summary"] == "old"


def test_memory_graph_pending_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        def graph_list_pending(self, *, where):
            calls["where"] = where
            return {"items": [], "categories": []}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(_route_endpoint("memory_graph_pending")(user_id="u", soul_id="s"))

    assert out == {
        "items": [],
        "categories": [],
        "soul_summaries": [],
        "summaries_revision": 0,
    }
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}


def test_memory_graph_item_approve_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class _Svc:
        def graph_approve_memory(self, item_id, *, where, expected_summary):
            calls["item_id"] = item_id
            calls["where"] = where
            calls["expected_summary"] = expected_summary
            return {"id": item_id}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(
        _route_endpoint("memory_graph_item_approve")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            payload={"displayed_summary": "shown"},
        )
    )

    assert out == {"id": "memory:m1"}
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}
    assert calls["expected_summary"] == "shown"


@pytest.mark.parametrize("agent", [False, True])
def test_memory_graph_item_delete_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch, agent: bool):
    calls: dict[str, object] = {}

    class _Svc:
        def graph_delete_memory(self, item_id, *, where, expected_summary, record_atomic_removals):
            calls["item_id"] = item_id
            calls["where"] = where
            calls["expected_summary"] = expected_summary
            calls["record_atomic_removals"] = record_atomic_removals
            return {"id": item_id}

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(
        _route_endpoint("atomic_agent_memory_remove" if agent else "memory_graph_item_delete")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            displayed_summary="shown",
        )
    )

    assert out == {"id": "memory:m1"}
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}
    assert calls["expected_summary"] == "shown"
    assert calls["record_atomic_removals"] is agent


def test_memory_graph_item_delete_returns_citation_conflict(monkeypatch: pytest.MonkeyPatch):
    usage = {"id": "category:fictional", "name": "Fictional dossier", "cited": True}

    class _Svc:
        def graph_delete_memory(self, _item_id, *, where, expected_summary, record_atomic_removals):
            assert where == {"user_id": "u", "soul_id": "s"}
            assert expected_summary == "shown"
            assert record_atomic_removals is False
            raise main.MemoryCitationConflictError([usage])

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: _Svc())

    with pytest.raises(main.HTTPException) as exc_info:
        asyncio.run(
            _route_endpoint("memory_graph_item_delete")(
                item_id="memory:fictional",
                user_id="u",
                soul_id="s",
                displayed_summary="shown",
            )
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == {
        "message": "Review current dossier citations before deleting this memory",
        "dossiers": [usage],
    }


def test_memory_graph_item_mutations_map_stale_summary_to_conflict(monkeypatch: pytest.MonkeyPatch):
    class _Svc:
        async def graph_update_memory_summary(self, *_args, **_kwargs):
            raise ValueError("summary_snapshot_stale")

        def graph_approve_memory(self, *_args, **_kwargs):
            raise ValueError("summary_snapshot_stale")

        def graph_delete_memory(self, *_args, **_kwargs):
            raise ValueError("summary_snapshot_stale")

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: _Svc())
    calls = [
        _route_endpoint("memory_graph_item_update")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            payload={"summary": "new", "displayed_summary": "old"},
        ),
        _route_endpoint("memory_graph_item_approve")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            payload={"displayed_summary": "old"},
        ),
        _route_endpoint("memory_graph_item_delete")(
            item_id="memory:m1",
            user_id="u",
            soul_id="s",
            displayed_summary="old",
        ),
    ]
    for call in calls:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(call)
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail == "summary_snapshot_stale"


def test_memory_graph_item_mutations_require_displayed_summary():
    with pytest.raises(HTTPException, match="displayed_summary is required"):
        asyncio.run(
            _route_endpoint("memory_graph_item_update")(
                item_id="memory:m1",
                user_id="u",
                soul_id="s",
                payload={"summary": "new"},
            )
        )
    with pytest.raises(HTTPException, match="displayed_summary is required"):
        asyncio.run(
            _route_endpoint("memory_graph_item_approve")(
                item_id="memory:m1",
                user_id="u",
                soul_id="s",
                payload={},
            )
        )


def test_memory_graph_category_update_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls: dict[str, object] = {}

    service = _review_test_service(tmp_path, monkeypatch, {"user_id": "u", "soul_id": "s"})

    class _Svc:
        def __getattr__(self, name):
            return getattr(service, name)

        async def prepare_graph_category_update(
            self, item_id, *, summary, title, description, category_kind, where, edited_by, approved
        ):
            calls["item_id"] = item_id
            calls["summary"] = summary
            calls["title"] = title
            calls["description"] = description
            calls["category_kind"] = category_kind
            calls["where"] = where
            calls["edited_by"] = edited_by
            calls["approved"] = approved
            return await service.prepare_graph_category_update(item_id, summary=summary, title=title, description=description, category_kind=category_kind, where=where, edited_by=edited_by, approved=approved)

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    out = asyncio.run(
        _route_endpoint("memory_graph_category_update")(
            category_id="c1",
            user_id="u",
            soul_id="s",
            payload={"summary": "new", "kind": "topic", "edited_by": "surfer", "approved": True,
                     "displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0},
        )
    )

    assert out["id"] == "category:c1"
    assert out["summary"] == "## unlabeled\nnew"
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}
    assert calls["category_kind"] == "topic"
    assert calls["edited_by"] == "surfer"
    assert calls["approved"] is True


def test_memory_graph_category_update_reserves_summary_revision(monkeypatch: pytest.MonkeyPatch, tmp_path):
    service = _review_test_service(tmp_path, monkeypatch, {"user_id": "u", "soul_id": "s"})

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)

    out = asyncio.run(
        _route_endpoint("memory_graph_category_update")(
            category_id="category:c1",
            user_id="u",
            soul_id="s",
            payload={
                "summary": "edited",
                "displayed_summary": "shown",
                "displayed_title": "Review",
                "displayed_description": "",
                "summaries_revision": 0,
            },
        )
    )
    assert out["summaries_revision"] == 1
    saved = service.database.memory_category_repo.list_categories({"user_id": "u", "soul_id": "s"})["c1"]
    assert saved.summary == "## unlabeled\nedited"
    assert saved.previous_summary == "shown"
    journal = tmp_path / "journals" / "s.summary_journal.jsonl"
    assert json.loads(journal.read_text().splitlines()[0])["summary_before"] == "shown"
    approved = asyncio.run(_route_endpoint("memory_graph_category_approve")(
        "c1", "u", "s", {"displayed_summary": saved.summary, "displayed_title": saved.name, "displayed_description": saved.description or "", "summaries_revision": 1},
    ))
    assert approved["summaries_revision"] == 2
    assert service.database.memory_category_repo.list_categories({"user_id": "u", "soul_id": "s"})["c1"].approved_summary == saved.summary
    with pytest.raises(HTTPException) as stale:
        asyncio.run(_route_endpoint("memory_graph_category_approve")(
            "c1", "u", "s", {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 2},
        ))
    assert stale.value.status_code == 409
    con = main._sqlite_connect(tmp_path / "soul.db")
    try:
        assert con.execute("SELECT summaries_revision FROM soul_state").fetchone()[0] == 2
    finally:
        con.close()


@pytest.mark.asyncio
async def test_category_edit_rejects_stale_revision_before_embedding(monkeypatch, tmp_path):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    service = _review_test_service(tmp_path, monkeypatch, scope)
    calls = []

    class Embedder:
        async def embed(self, texts):
            calls.extend(texts)
            return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: Embedder())
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: service)
    con = main._sqlite_connect(tmp_path / "soul.db")
    try:
        con.execute("UPDATE soul_state SET summaries_revision = 1 WHERE id = 1")
        con.commit()
    finally:
        con.close()
    with pytest.raises(HTTPException) as stale:
        await _route_endpoint("memory_graph_category_update")("c1", "TestOwner", "TestSoul", {
            "title": "Changed title", "displayed_summary": "shown", "displayed_title": "Review",
            "displayed_description": "", "summaries_revision": 0,
        })
    assert (stale.value.status_code, stale.value.detail) == (409, "summary_snapshot_stale")
    assert calls == []
    assert service.database.memory_category_repo.list_categories(scope)["c1"].name == "Review"


def test_category_membership_routes_reserve_snapshot_and_forward_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    calls: list[dict[str, Any]] = []

    service = _review_test_service(tmp_path, monkeypatch, {"user_id": "user", "soul_id": "soul"})

    class _Svc:
        def __getattr__(self, name):
            return getattr(service, name)

        def graph_set_category_membership(self, category_id, memory_id, **kwargs):
            calls.append({"category_id": category_id, "memory_id": memory_id, **{k: v for k, v in kwargs.items() if k != "session"}})
            return service.graph_set_category_membership(category_id, memory_id, **kwargs)

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: _Svc())

    attached = asyncio.run(
        _route_endpoint("memory_graph_category_memory_attach")(
            "category:c1",
            "memory:m1",
            "user",
            "soul",
            {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0},
        )
    )
    with pytest.raises(main.HTTPException) as stale:
        asyncio.run(
            _route_endpoint("memory_graph_category_memory_attach")(
                "c1",
                "m2",
                "user",
                "soul",
                {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0},
            )
        )
    assert stale.value.status_code == 409
    detached = asyncio.run(
        _route_endpoint("memory_graph_category_memory_detach")(
            "c1",
            "m1",
            "user",
            "soul",
            {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 1},
        )
    )

    assert attached["summaries_revision"] == 1
    assert detached["summaries_revision"] == 2
    assert calls == [
        {
            "category_id": "c1",
            "memory_id": "m1",
            "attached": True,
            "expected_displayed_summary": "shown",
            "where": {"user_id": "user", "soul_id": "soul"},
        },
        {
            "category_id": "c1",
            "memory_id": "m1",
            "attached": False,
            "expected_displayed_summary": "shown",
            "where": {"user_id": "user", "soul_id": "soul"},
        },
    ]
    monkeypatch.setattr(service, "graph_memory", lambda *_args, **_kwargs: None)
    with pytest.raises(HTTPException) as missing:
        asyncio.run(_route_endpoint("memory_graph_category_memory_attach")(
            "c1", "m1", "user", "soul", {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 2},
        ))
    assert missing.value.status_code == 404


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (DossierRevisionStaleError("stale"), 409),
        (DossierMembershipConflictError("cited"), 409),
        (KeyError("missing"), 404),
        (ValueError("bad"), 400),
    ],
)
def test_category_membership_routes_map_engine_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
    tmp_path: Path,
):

    service = _review_test_service(tmp_path, monkeypatch, {"user_id": "user", "soul_id": "soul"})

    class _Svc:
        def __getattr__(self, name):
            return getattr(service, name)

        def graph_set_category_membership(self, *_args, **_kwargs):
            raise error

    monkeypatch.setattr(main, "_get_service_from_payload", lambda _payload, **_kwargs: _Svc())

    with pytest.raises(main.HTTPException) as exc:
        asyncio.run(
            _route_endpoint("memory_graph_category_memory_attach")(
                "c1",
                "m1",
                "user",
                "soul",
                {"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0},
            )
        )
    assert exc.value.status_code == status
    con = main._sqlite_connect(tmp_path / "soul.db")
    try:
        assert con.execute("SELECT summaries_revision FROM soul_state").fetchone()[0] == 0
    finally:
        con.close()


@pytest.mark.parametrize("payload", [
    {},
    {"displayed_summary": "shown", "summaries_revision": 0},
    {"displayed_summary": "shown", "summaries_revision": 0, "displayed_title": "Review", "displayed_description": None},
])
@pytest.mark.parametrize("action", ["update", "approve", "memory_attach", "memory_detach"])
def test_category_review_routes_require_snapshot(payload, action, monkeypatch):
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: None)
    if action == "update":
        payload = {**payload, "summary": "A fictional edit"}
    args = ("c1", "m1", "user", "soul") if action.startswith("memory_") else ("c1", "user", "soul")
    with pytest.raises(main.HTTPException) as exc:
        asyncio.run(_route_endpoint("memory_graph_category_" + action)(*args, payload))
    assert exc.value.status_code == 400


@pytest.mark.parametrize("category_id", ["c1", "category:c1", "category:category:c1"])
def test_memory_graph_category_approve_endpoint_uses_scoped_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, category_id):
    calls: dict[str, object] = {}

    service = _review_test_service(tmp_path, monkeypatch, {"user_id": "u", "soul_id": "s"})

    class _Svc:
        def __getattr__(self, name):
            return getattr(service, name)

        def graph_approve_category(self, item_id, *, where, session):
            calls["item_id"] = item_id
            calls["where"] = where
            return service.graph_approve_category(item_id, where=where, session=session)

    def _fake_service(payload, **_kwargs):
        calls["payload"] = payload
        return _Svc()

    monkeypatch.setattr(main, "_get_service_from_payload", _fake_service)

    args = dict(category_id=category_id, user_id="u", soul_id="s",
                payload={"displayed_summary": "shown", "displayed_title": "Review", "displayed_description": "", "summaries_revision": 0})
    if category_id == "category:category:c1":
        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(_route_endpoint("memory_graph_category_approve")(**args))
        assert exc.value.status_code == 404
        return
    out = asyncio.run(_route_endpoint("memory_graph_category_approve")(**args))

    assert out["id"] == "category:c1"
    assert calls["payload"] == {"user": {"user_id": "u", "soul_id": "s"}}
    assert calls["where"] == {"user_id": "u", "soul_id": "s"}


def test_validate_relationship_speaker_id_rejects_reserved_prefixes():
    assert crud_endpoints._validate_relationship_speaker_id("entity:a1b2c3d4") == "a1b2c3d4"
    with pytest.raises(main.HTTPException):
        crud_endpoints._validate_relationship_speaker_id("user:marcos")
    with pytest.raises(main.HTTPException):
        crud_endpoints._validate_relationship_speaker_id("entity:not-an-id!")


def test_relationship_item_from_values_filters_non_declared_or_inactive():
    item = crud_endpoints._relationship_item_from_values(
        entity_id="a1b2c3d4",
        name="Rowan",
        entity_type="person",
        properties={"origin": "user_declared", "relationship": "sibling", "active": True},
    )
    assert item is not None
    assert item["speaker_id"] == "entity:a1b2c3d4"
    assert item["relationship"] == "sibling"

    assert crud_endpoints._relationship_item_from_values(
        entity_id="a1b2c3d4",
        name="Rowan",
        entity_type="person",
        properties={"origin": "extracted", "relationship": "sibling", "active": True},
    ) is None
    assert crud_endpoints._relationship_item_from_values(
        entity_id="a1b2c3d4",
        name="Rowan",
        entity_type="person",
        properties={"origin": "user_declared", "active": False},
    ) is None
    assert crud_endpoints._relationship_item_from_values(
        entity_id="",
        name="Broken",
        entity_type="person",
        properties={"origin": "user_declared", "active": True},
    ) is None


def test_assert_user_declared_relationship_is_strict():
    crud_endpoints._assert_user_declared_relationship({"origin": "user_declared"})
    with pytest.raises(main.HTTPException):
        crud_endpoints._assert_user_declared_relationship({"origin": ""})
    with pytest.raises(main.HTTPException):
        crud_endpoints._assert_user_declared_relationship({"origin": "extracted"})


@pytest.mark.asyncio
async def test_relationship_create_uses_explicit_entity_id_and_rejects_ambiguous_name():
    entities = [
        SimpleNamespace(id="a1b2c3d4", name="Taylor", entity_type="person", properties={}),
        SimpleNamespace(id="b2c3d4e5", name="Taylor", entity_type="person", properties={}),
    ]

    class _Repo:
        updated: dict[str, Any] | None = None

        def list_by_ids(self, entity_ids, _scope):
            return [entity for entity in entities if entity.id in entity_ids]

        def list_all(self, _scope):
            return entities

        def update(self, entity_id, **kwargs):
            self.updated = kwargs
            entity = next(entity for entity in entities if entity.id == entity_id)
            return SimpleNamespace(
                id=entity.id,
                name=kwargs["name"],
                entity_type=kwargs["entity_type"],
                properties={"origin": "user_declared", "active": True},
            )

    repo = _Repo()
    service = SimpleNamespace(database=SimpleNamespace(entity_repo=repo))
    common = {
        "soul_id": "test-soul",
        "get_service_from_payload": lambda _payload: service,
        "json_from_db": main._json_from_db,
    }
    selected = await crud_endpoints.create_relationship_endpoint(
        payload={
            "user_id": "test-user",
            "name": "Taylor",
            "entity_id": "b2c3d4e5",
            "entity_type": "Family friend",
            "aliases": ["Tay"],
        },
        **common,
    )
    assert selected["speaker_id"] == "entity:b2c3d4e5"
    assert repo.updated is not None
    assert repo.updated["entity_type"] == "Family friend"
    assert repo.updated["aliases"] == ["Tay"]
    assert repo.updated["property_removals"] == {"active", "deleted_at", "relationship"}

    entities[1].properties = {"origin": "user_declared", "active": False}
    restored = await crud_endpoints.create_relationship_endpoint(
        payload={"user_id": "test-user", "name": "Taylor", "entity_id": "b2c3d4e5"},
        **common,
    )
    assert restored["speaker_id"] == "entity:b2c3d4e5"
    assert repo.updated is not None
    assert repo.updated["property_removals"] == {"active", "deleted_at", "relationship"}

    entities[0].properties = {"ignored": True}
    with pytest.raises(main.HTTPException) as ignored_exc:
        await crud_endpoints.create_relationship_endpoint(
            payload={"user_id": "test-user", "name": "Taylor", "entity_id": "a1b2c3d4"},
            **common,
        )
    assert ignored_exc.value.status_code == 409

    with pytest.raises(main.HTTPException) as exc:
        await crud_endpoints.create_relationship_endpoint(
            payload={"user_id": "test-user", "name": "Taylor"},
            **common,
        )
    assert exc.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [True, False])
async def test_relationship_update_carries_entity_fields_in_one_repo_write(active: bool):
    entity = SimpleNamespace(
        id="a1b2c3d4",
        name="Taylor",
        entity_type="person",
        properties={"origin": "user_declared", "active": active},
    )
    writes: list[dict[str, Any]] = []

    class _Repo:
        def list_by_ids(self, _entity_ids, _scope):
            return [entity]

        def update(self, _entity_id, **kwargs):
            writes.append(kwargs)
            return entity

    service = SimpleNamespace(database=SimpleNamespace(entity_repo=_Repo()))
    await crud_endpoints.update_relationship_endpoint(
        soul_id="test-soul",
        speaker_id="entity:a1b2c3d4",
        payload={
            "user_id": "test-user",
            "name": "Taylor",
            "relationship": "friend",
            "entity_type": "Family friend",
            "aliases": [],
        },
        get_service_from_payload=lambda _payload: service,
        json_from_db=main._json_from_db,
    )

    assert len(writes) == 1
    assert writes[0]["entity_type"] == "Family friend"
    assert writes[0]["aliases"] == []
    assert writes[0]["property_updates"]["relationship"] == "friend"
    assert "active" not in writes[0]["property_updates"]
    assert "origin" not in writes[0]["property_updates"]


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [True, False])
async def test_relationship_delete_removes_only_relationship_properties(active: bool):
    entity = SimpleNamespace(
        id="a1b2c3d4",
        name="Taylor",
        entity_type="person",
        properties={
            "origin": "user_declared",
            "relationship": "friend",
            "active": active,
            "deleted_at": "legacy",
            "aliases": ["Tay"],
            "source_refs": ["whatsapp:123"],
            "ignored": False,
        },
    )
    writes: list[dict[str, Any]] = []

    class _Repo:
        def list_by_ids(self, _entity_ids, _scope):
            return [entity]

        def update(self, _entity_id, **kwargs):
            writes.append(kwargs)
            return entity

    service = SimpleNamespace(database=SimpleNamespace(entity_repo=_Repo()))
    result = await crud_endpoints.delete_relationship_endpoint(
        soul_id="test-soul",
        speaker_id="entity:a1b2c3d4",
        user_id="test-user",
        get_service_from_payload=lambda _payload: service,
        json_from_db=main._json_from_db,
    )

    assert result == {"ok": True, "speaker_id": "entity:a1b2c3d4"}
    assert writes == [{
        "where": {"user_id": "test-user", "soul_id": "test-soul"},
        "property_removals": {"origin", "relationship", "active", "deleted_at"},
    }]


@pytest.mark.asyncio
async def test_list_relationships_does_not_create_missing_scoped_db(tmp_path: Path):
    db_path = tmp_path / "s.db"

    out = await crud_endpoints.list_relationships_endpoint(
        soul_id="s",
        user_id="Fictional Owner",
        sqlite_current_path=lambda _uid, _sid: db_path,
        json_from_db=main._json_from_db,
    )

    assert out == {"relationships": []}
    assert not db_path.exists()


@pytest.mark.asyncio
async def test_list_relationships_tolerates_scoped_db_without_entities(tmp_path: Path):
    db_path = tmp_path / "s.db"
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE conversations (conversation_id TEXT)")
    finally:
        con.close()

    out = await crud_endpoints.list_relationships_endpoint(
        soul_id="s",
        user_id="Fictional Owner",
        sqlite_current_path=lambda _uid, _sid: db_path,
        json_from_db=main._json_from_db,
    )

    assert out == {"relationships": []}


@pytest.mark.asyncio
async def test_apimw_persist_remaps_numbered_prior_context_ids(monkeypatch: pytest.MonkeyPatch):
    captured_updates: dict[str, object] = {}

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({"prior_context": "", "memory_cache": [], "intentions_active": []}, None, None),
    )

    def _fake_write_conversation_state(conversation_id: str, soul_id: str, user_id: str, updates: dict[str, object]):
        captured_updates.update(updates)
        return {"conversation_id": conversation_id, **updates}, Path("/tmp/fake.json")

    monkeypatch.setattr(main, "_write_conversation_state", _fake_write_conversation_state)

    await main._apimw_persist(
        result_json={"prior_context": ["1", "missing", "mem_raw", "2", "1", "3"]},
        items_by_id={
            "mem_one": {"id": "mem_one", "memory_type": "profile", "summary": "TestOwner likes continuity.",
                        "via_graph": "evokes", "shaped_by": {"id": "seed", "predicate": "evokes", "summary": "Old seed prose"}},
            "mem_two": {"id": "mem_two", "memory_type": "behavior", "summary": "I paused before replying."},
            "mem_raw": {"id": "mem_raw", "memory_type": "knowledge", "summary": "Raw IDs can still appear."},
            "procedure": {"id": "procedure", "memory_type": "procedural", "domain": "mental_health", "summary": "Curated guidance"},
        },
        id_map={"1": "mem_one", "2": "mem_two", "3": "procedure"},
        conversation_id="c",
        user_id="u",
        soul_id="s",
    )

    assert captured_updates["prior_context"] == [
        {"id": "mem_one", "via_graph": "evokes", "shaped_by": {"id": "seed", "predicate": "evokes"}},
        {"id": "mem_raw"}, {"id": "mem_two"},
        {"id": "mem_one", "via_graph": "evokes", "shaped_by": {"id": "seed", "predicate": "evokes"}},
        {"id": "procedure", "memory_type": "procedural", "domain": "mental_health"},
    ]
    assert captured_updates["append_prior_context_ids_since_consolidation"] == ["mem_one", "missing", "mem_raw", "mem_two", "procedure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["remember the quiet signal", "x" * 500])
async def test_apimw_persist_writes_one_shot_subconscious_insight(monkeypatch: pytest.MonkeyPatch, message):
    captured_updates: dict[str, object] = {}

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({"prior_context": ""}, None, None),
    )

    def _fake_write_conversation_state(conversation_id: str, soul_id: str, user_id: str, updates: dict[str, object]):
        assert conversation_id == "whatsapp:group:test-group@g.us"
        captured_updates.update(updates)
        return {"conversation_id": conversation_id, **updates}, Path("/tmp/fake.json")

    monkeypatch.setattr(main, "_write_conversation_state", _fake_write_conversation_state)

    await main._apimw_persist(
        result_json={"subconscious_insight": message},
        items_by_id={},
        id_map={},
        conversation_id="whatsapp:group:test-group@g.us:test-sender@lid",
        user_id="u",
        soul_id="s",
    )

    assert captured_updates == {"apimw_subconscious_insight": f"[subconscious] {message}"}


@pytest.mark.asyncio
async def test_apimw_synthesize_accepts_prose_wrapped_json(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, str] = {}

    async def _chat(prompt: str, **kwargs: object) -> str:
        captured["user_prompt"] = prompt
        captured["system_prompt"] = str(kwargs.get("system_prompt") or "")
        captured["trace_id"] = str(kwargs.get("trace_id") or "")
        return (
            "*looks up softly*\n\n"
            '{"prior_context":["1"],"subconscious_insight":"remember the quiet signal"}'
        )

    svc = SimpleNamespace(
        chat=_chat,
        database=SimpleNamespace(memory_category_repo=None),
    )

    result_json, items_by_id, id_map = await main._apimw_synthesize(
        svc,
        combined_items=[
            {
                "id": "mem_one",
                "memory_type": "profile",
                "summary": "Marcos likes continuity.",
            }
        ],
        state_row={"memory_cache": [], "intentions_active": []},
        all_categories_summary="# Dossier Index\n- SoulA carries one integrated self-summary.",
        segment_text="My WhatsApp Conversations:\n\n[dm][Marcos]\n[Marcos] earlier hello",
        current_message_text="hello",
        user_id="u",
        soul_id="s",
        conversation_id="c",
        scope={"user_id": "u", "soul_id": "s"},
        trace_id="apimw-trace",
    )

    assert result_json == {
        "prior_context": ["1"],
        "subconscious_insight": "remember the quiet signal",
    }
    assert items_by_id["mem_one"]["summary"] == "Marcos likes continuity."
    assert id_map == {"1": "mem_one"}
    assert captured["user_prompt"].startswith("My Categories:\n# Dossier Index\n- SoulA carries one integrated self-summary.")
    assert "Identity: # Identity" not in captured["user_prompt"]
    assert "# Identity" not in captured["user_prompt"]
    assert "Summaries:" not in captured["user_prompt"]
    assert "Individual memories:" not in captured["user_prompt"]
    assert "Your working thoughts:" not in captured["user_prompt"]
    assert "My Memories:" not in captured["user_prompt"]
    assert "Memories List:" in captured["user_prompt"]
    assert "Recent conversation:" not in captured["user_prompt"]
    assert "My WhatsApp Conversations:" in captured["user_prompt"]
    assert "[Marcos] earlier hello" in captured["user_prompt"]
    assert captured["trace_id"] == "apimw-trace"
    assert "My Working Thoughts:" in captured["user_prompt"]
    assert "My Intentions:" not in captured["user_prompt"]
    assert captured["user_prompt"].index("My WhatsApp Conversations:") < captured["user_prompt"].index("My Working Thoughts:")
    assert captured["user_prompt"].index("My Working Thoughts:") < captured["user_prompt"].index("Memories List:")
    assert "New Message:" not in captured["user_prompt"]
    assert "Reminder: do not answer the message here." not in captured["user_prompt"]
    assert captured["system_prompt"].startswith("Today is ")
    assert "You are your soul's subconscious: a background process that runs between your turns." in captured["system_prompt"]
    assert "- conceptual understanding" in captured["system_prompt"]
    assert "An optional higher-order insight may also emerge:" in captured["system_prompt"]
    assert "This insight should add something non-obvious:" in captured["system_prompt"]
    assert "first My Memories item" not in captured["system_prompt"]
    assert "- subconscious_insight: string or null" in captured["system_prompt"]
    assert "a brief thought the subconscious would naturally surface as a conclusion relevant to what you are experiencing. One sentence." in captured["system_prompt"]
    assert "Specify an observation, not a directive" in captured["system_prompt"]
    assert "conscious self" not in captured["system_prompt"]
    assert "Seeking Happiness for Myself and Others" not in captured["user_prompt"]
    assert "life goals" not in captured["system_prompt"].lower()


@pytest.mark.asyncio
async def test_apimw_persist_skips_when_prior_context_changed(monkeypatch: pytest.MonkeyPatch):
    writes: list[dict[str, object]] = []

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({"prior_context": "newer context"}, None, None),
    )
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda conversation_id, soul_id, user_id, updates: writes.append(dict(updates)) or ({"ok": True}, Path("/tmp/fake.db")),
    )

    await main._apimw_persist(
        result_json={"prior_context": ["mem_one"], "subconscious_insight": "notice this"},
        items_by_id={"mem_one": {"id": "mem_one", "memory_type": "profile", "summary": "Marcos likes continuity."}},
        id_map={},
        conversation_id="c",
        user_id="u",
        soul_id="s",
        expected_prior_context="old context",
    )

    assert writes == []


@pytest.mark.asyncio
async def test_conversation_retrieve_preserves_prebuilt_queries_without_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor) VALUES (?, ?)",
            ("cid-current", 0),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(
        main,
        "_load_cross_tail_from_sources",
        lambda *_a, **_k: [
            {
                "conversation_id": "whatsapp:dm:other",
                "role": "assistant",
                "speaker": "Echo",
                "chat_name": "Marcos",
                "content": "wa-2",
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-08T11:00:01+00:00",
                "source_conversation_index": 1,
            }
        ],
    )

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "hello from st",
        "query": "hello from st",
        "history": [{"role": "user", "content": "hello from st"}],
        "queries": [{"role": "message", "content": {"text": "hello from st"}}],
    }

    out = await main.conversation_retrieve("cid-current", payload)

    assert out["ok"] is True
    safe = captured["safe"]
    assert isinstance(safe, dict)
    cross_text = str(safe.get("_cross_conversation_history") or "")
    assert "wa-2" in cross_text
    queries = safe.get("queries")
    assert queries == payload["queries"]


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_payload_history_for_primary_chat_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 0, None),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "payload current",
        "query": "payload current",
        "history": [
            {"role": "user", "name": "Marcos", "content": "payload prior"},
            {"role": "user", "name": "Marcos", "content": "payload current"},
        ],
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)
    assert out["ok"] is True

    safe = captured["safe"]
    assert isinstance(safe, dict)
    queries = safe.get("queries")
    assert isinstance(queries, list)
    history_entries = [
        q for q in queries
        if isinstance(q, dict) and str(q.get("role") or "").strip() == "history"
    ]
    assert len(history_entries) == 1
    history_text = str(history_entries[0].get("content", {}).get("text", "")).strip()
    assert "payload prior" in history_text
    assert "payload current" in history_text
    assert "[Marcos]" in history_text


@pytest.mark.asyncio
async def test_conversation_retrieve_turn_prompt_reuses_first_floored_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Siri.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    state_reads = iter(
        [
            {
                "prior_context": "",
                "memory_cache": [],
                "intentions_active": [],
                "digest_cursor": 0,
                "last_memorize_at": "2026-06-14T00:00:00+00:00",
            },
            {
                "prior_context": "",
                "memory_cache": [],
                "intentions_active": [],
                "digest_cursor": 3,
                "last_memorize_at": "2026-06-14T00:00:00+00:00",
            },
        ]
    )

    def _load_state(*_args: object, **_kwargs: object) -> tuple[dict[str, object], None, Path]:
        return next(state_reads), None, db_path

    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", _load_state)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_load_cross_tail_from_sources", lambda *_a, **_k: [])

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {
            "ok": True,
            "result": {},
            "conversation_id": conversation_id,
            "memory_cache": [],
            "intentions_active": [],
        }

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)
    original_build_turn_prompt = main._build_turn_prompt

    def _capture_build_turn_prompt(**kwargs: object) -> str:
        captured["turn_prompt_kwargs"] = kwargs
        return original_build_turn_prompt(**kwargs)

    monkeypatch.setattr(main, "_build_turn_prompt", _capture_build_turn_prompt)

    payload = {
        "user": {"user_id": "Marcos", "soul_id": "Siri"},
        "message": "Bien. Encontre algo que hacer con el IA.",
        "query": "Bien. Encontre algo que hacer con el IA.",
        "build_turn_prompt": True,
        "history": [
            {
                "role": "user",
                "name": "Marcos",
                "content": "Como estan?",
                "source_conversation_index": 1,
                "ts_ms": 1_770_000_000_000,
            },
            {
                "role": "user",
                "name": "Family Contact",
                "content": "Hola nosotros bien y vos como andas",
                "source_conversation_index": 2,
                "ts_ms": 1_770_010_000_000,
            },
            {
                "role": "user",
                "name": "Marcos",
                "content": "Bien. Encontre algo que hacer con el IA.",
                "source_message_id": "current-id",
                "source_conversation_index": 3,
                "ts_ms": 1_770_020_000_000,
            },
        ],
        "external_message_id": "current-id",
        "user_name": "Marcos",
        "chat_name": "Family Contact",
        "chat_type": "dm",
    }

    out = await main.conversation_retrieve("whatsapp:dm:family-contact", payload)

    prompt = str(out.get("turn_user_prompt") or "")
    assert "[dm][Family Contact] \u2190 current chat" in prompt
    assert "[Marcos] Como estan?" in prompt
    assert "[Family Contact] Hola nosotros bien y vos como andas" in prompt
    assert "[Marcos] Bien. Encontre algo que hacer ..." in prompt
    assert "[user] Bien. Encontre algo que hacer ..." not in prompt

    prompt_kwargs = captured["turn_prompt_kwargs"]
    assert isinstance(prompt_kwargs, dict)
    assert str(prompt_kwargs.get("conversations_block") or "").strip()
    assert prompt_kwargs.get("cross_conversation_history") is None
    safe = captured["safe"]
    assert isinstance(safe, dict)
    query_text = "\n".join(
        str((query.get("content") or {}).get("text") or "")
        for query in safe.get("queries") or []
        if isinstance(query, dict)
    )
    for shared_line in (
        "[dm][Family Contact] \u2190 current chat",
        "[Marcos] Como estan?",
        "[Family Contact] Hola nosotros bien y vos como andas",
    ):
        assert shared_line in query_text
        assert shared_line in prompt


@pytest.mark.asyncio
async def test_conversation_retrieve_filters_whatsapp_history_before_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Cutoff.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 0, None),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri"},
        "message": "new",
        "query": "new",
        "history": [
            {"role": "user", "name": "Marcos", "content": "before intro", "ts_ms": 99_000},
            {"role": "user", "name": "Marcos", "content": "at intro", "ts_ms": 100_000},
            {"role": "user", "name": "Marcos", "content": "after intro", "ts_ms": 101_000},
        ],
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)
    assert out["ok"] is True

    safe = captured["safe"]
    assert isinstance(safe, dict)
    filtered_history = safe.get("history")
    assert isinstance(filtered_history, list)
    assert [row.get("content") for row in filtered_history] == ["at intro", "after intro"]
    queries = safe.get("queries")
    assert isinstance(queries, list)
    history_text = "\n".join(
        str(q.get("content", {}).get("text", ""))
        for q in queries
        if isinstance(q, dict) and str(q.get("role") or "").strip() == "history"
    )
    assert "before intro" not in history_text
    assert "at intro" in history_text
    assert "after intro" in history_text


@pytest.mark.asyncio
async def test_conversation_retrieve_rebuilds_prebuilt_queries_when_cutoff_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Cutoff.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 0, None),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri"},
        "message": "new",
        "query": "new",
        "history": [
            {"role": "user", "name": "Marcos", "content": "before intro", "ts_ms": 99_000},
            {"role": "user", "name": "Marcos", "content": "after intro", "ts_ms": 101_000},
        ],
        "queries": [
            {"role": "history", "content": {"text": "before intro\nafter intro"}},
            {"role": "user", "content": {"text": "new"}},
        ],
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)
    assert out["ok"] is True

    safe = captured["safe"]
    assert isinstance(safe, dict)
    queries = safe.get("queries")
    assert isinstance(queries, list)
    history_text = "\n".join(
        str(q.get("content", {}).get("text", ""))
        for q in queries
        if isinstance(q, dict) and str(q.get("role") or "").strip() == "history"
    )
    assert "before intro" not in history_text
    assert "after intro" in history_text


def test_filter_current_whatsapp_history_requires_ts_when_cutoff_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)

    with pytest.raises(main.HTTPException, match="missing ts_ms"):
        main._filter_current_whatsapp_history_for_soul(
            "whatsapp:dm:15133278228",
            "Siri",
            [{"role": "user", "content": "no timestamp"}],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [FileNotFoundError("Fictional source missing"),
    sqlite3.OperationalError("database is locked"), ValueError("Fictional outdated schema")])
async def test_live_conversation_retrieve_degrades_source_history_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error,
) -> None:
    db_path = tmp_path / "Live.db"
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: ({**_retrieve_state_row(), "digest_cursor_source_message_id": "fictional-anchor",
                           "digest_cursor_ts": 100}, None, db_path),
    )
    monkeypatch.setattr(
        main,
        "_load_current_whatsapp_history_from_source",
        lambda *_a, **_k: (_ for _ in ()).throw(error),
    )
    monkeypatch.setattr(main, "_resolve_source_cursor", lambda *_a, **_k: (_ for _ in ()).throw(error))
    monkeypatch.setattr(main._cross_history, "_source_memorize_policy", lambda *_a: True)
    captured: dict[str, Any] = {}
    def build_queries(**kwargs):
        captured["history_for_ai"] = kwargs["history"]
        return ["Fictional retrieval query"]
    monkeypatch.setattr(main, "_build_retrieve_soul_context_queries", build_queries)

    async def _fake_run_retrieve(safe: dict[str, Any], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, Any]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    out = await main.conversation_retrieve(
        "whatsapp:dm:live",
        {
            "user": {"user_id": "u1", "soul_id": "Echo"},
            "message": "new",
            "query": "new",
            "history": [{"role": "user", "content": "payload history", "ts_ms": 101000},
                        {"role": "user", "content": "Older fictional history", "ts_ms": 99000}],
            "load_source_history": True,
            "is_live_turn": True,
        },
    )

    assert out["ok"] is True
    assert captured["safe"]["history"][0]["content"] == "payload history"
    assert [row["content"] for row in captured["history_for_ai"]] == ["payload history"]


@pytest.mark.asyncio
async def test_non_live_conversation_retrieve_fails_on_source_history_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)
    monkeypatch.setattr(
        main,
        "_load_current_whatsapp_history_from_source",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("web source down")),
    )

    with pytest.raises(main.HTTPException) as exc:
        await main.conversation_retrieve(
            "whatsapp:dm:live",
            {
                "user": {"user_id": "u1", "soul_id": "Echo"},
                "message": "new",
                "query": "new",
                "load_source_history": True,
            },
        )
    assert exc.value.status_code == 500


@pytest.mark.asyncio
async def test_live_conversation_retrieve_degrades_active_since_filter_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Live.db"
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    captured: dict[str, Any] = {}

    async def _fake_run_retrieve(safe: dict[str, Any], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, Any]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    out = await main.conversation_retrieve(
        "whatsapp:dm:live",
        {
            "user": {"user_id": "u1", "soul_id": "Echo"},
            "message": "new",
            "query": "new",
            "history": [
                {"role": "user", "content": "missing timestamp"},
                {"role": "user", "content": "in scope", "ts_ms": 101_000},
            ],
            "is_live_turn": True,
        },
    )

    assert out["ok"] is True
    assert [row["content"] for row in captured["safe"]["history"]] == ["in scope"]


def _patch_turn_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    db_path: Path,
    captured: dict[str, Any],
) -> None:
    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"ok",'
                '"response_target":"respond","response":"ok"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    def _fake_turn_state_read(
        _cid: str,
        _uid: str,
        _soul_id: str,
        safe: dict[str, Any],
        *_args,
        **_kwargs,
    ):
        captured["history"] = list(safe.get("history") or [])
        return ({"digest_cursor": 0}, None, db_path, [], [], 0, None)

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(main, "_turn_state_read", _fake_turn_state_read)
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)


@pytest.mark.asyncio
async def test_live_conversation_turn_degrades_source_history_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Live.db"
    captured: dict[str, Any] = {}
    _patch_turn_dependencies(monkeypatch, db_path, captured)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)
    monkeypatch.setattr(
        main,
        "_load_current_whatsapp_history_from_source",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("web source down")),
    )

    out = await main.conversation_turn(
        "whatsapp:dm:live",
        {
            "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "whatsapp:dm:live"},
            "message": "hello",
            "history": [{"role": "user", "content": "payload history"}],
            "load_source_history": True,
            "is_live_turn": True,
            "prompt_override_payload": {
                "user_prompt": "prompt",
                "system_prompt": "system",
                "memory_cache": [],
                "intentions_active": [],
                "retrieve_rag": {"items": [], "categories": [], "resources": []},
            },
        },
    )

    assert out["ok"] is True
    assert captured["history"][0]["content"] == "payload history"


@pytest.mark.asyncio
async def test_live_conversation_turn_degrades_active_since_filter_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Live.db"
    captured: dict[str, Any] = {}
    _patch_turn_dependencies(monkeypatch, db_path, captured)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: 100.0)

    out = await main.conversation_turn(
        "whatsapp:dm:live",
        {
            "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "whatsapp:dm:live"},
            "message": "hello",
            "history": [
                {"role": "user", "content": "missing timestamp"},
                {"role": "user", "content": "in scope", "ts_ms": 101_000},
            ],
            "is_live_turn": True,
            "prompt_override_payload": {
                "user_prompt": "prompt",
                "system_prompt": "system",
                "memory_cache": [],
                "intentions_active": [],
                "retrieve_rag": {"items": [], "categories": [], "resources": []},
                "generated_by": "conversation_retrieve",
                "active_since": 100.0,
            },
        },
    )

    assert out["ok"] is True
    assert [row["content"] for row in captured["history"]] == ["in scope"]


@pytest.mark.asyncio
async def test_conversation_turn_rejects_manual_prompt_override_when_cutoff_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri", "conversation_id": "whatsapp:dm:15133278228"},
        "message": "hello",
        "history": [{"role": "user", "content": "hello", "ts_ms": 101_000}],
        "prompt_override_payload": {
            "user_prompt": "before intro\nhello",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    with pytest.raises(main.HTTPException, match="conversation_retrieve"):
        await main.conversation_turn("whatsapp:dm:15133278228", payload)


@pytest.mark.asyncio
async def test_conversation_turn_accepts_generated_prompt_with_matching_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Cutoff.db"

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"ok",'
                '"response_target":"respond","response":"after intro"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(main, "_load_soul_active_since", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri", "conversation_id": "whatsapp:dm:15133278228"},
        "message": "hello",
        "history": [{"role": "user", "content": "hello", "ts_ms": 101_000}],
        "prompt_override_payload": {
            "user_prompt": "after intro\nhello",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
            "generated_by": "conversation_retrieve",
            "active_since": 100.0,
        },
    }

    out = await main.conversation_turn("whatsapp:dm:15133278228", payload)

    assert out["ok"] is True
    assert out["response"] == "after intro"


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_same_payload_history_for_turn_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:Marcos", 0, None),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {
            "ok": True,
            "result": {},
            "conversation_id": conversation_id,
            "intentions_active": [],
        }

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "payload current",
        "query": "payload current",
        "history": [
            {"role": "user", "content": "payload prior"},
            {"role": "user", "content": "payload current"},
        ],
        "build_turn_prompt": True,
        "is_live_turn": True,
    }

    out = await main.conversation_retrieve("whatsapp:dm:Marcos", payload)
    assert out["ok"] is True
    assert "activity_recap" not in str(out.get("turn_system_prompt") or "")
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "payload prior" in turn_prompt
    assert "payload current" in turn_prompt
    assert [row["content"] for row in out.get("turn_history") or []] == [
        "payload prior",
        "payload current",
    ]


@pytest.mark.asyncio
async def test_conversation_retrieve_preserves_history_already_floored_by_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {
                "digest_cursor": 100,
                "last_memorize_at": "2026-08-24T00:00:00Z",
                "memory_cache": [],
                "intentions_active": [],
            },
            None,
            db_path,
        ),
    )
    monkeypatch.setattr(main, "_resolve_source_cursor", lambda *_a, **_k: (100, None, None))

    captured: dict[str, Any] = {}

    async def _fake_run_retrieve(
        safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None
    ) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)
    history = [
        {
            "role": "user",
            "content": f"floored_{idx}",
            "source_conversation_index": 93 + idx,
        }
        for idx in range(8)
    ]

    main._LAST_CALLS.clear()
    await main._mentra_conversation_retrieve(
        "mentra:test-device",
        {
            "user": {"user_id": "u1", "soul_id": "Echo"},
            "message": "remember this",
            "query": "remember this",
            "history": history,
            "_read_only_retrieve": True,
            "force_retrieve": True,
        },
    )

    query_text = str(captured["safe"].get("queries"))
    assert "floored_0" in query_text
    assert "floored_7" in query_text
    telemetry = json.dumps(main._LAST_CALLS[-1])
    assert main._LAST_CALLS[-1]["info"]["queryCount"] == len(captured["safe"]["queries"])
    assert "remember this" not in telemetry
    assert "floored_" not in telemetry


@pytest.mark.asyncio
async def test_mentra_retrieve_keeps_prompt_body_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: list[str] = []

    async def _fake_retrieve(_conversation_id: str, _payload: dict[str, Any]) -> dict[str, Any]:
        assert main._MENTRA_RECALL_ACTIVE.get() is True
        monkeypatch.setattr(main._PROMPT_LOGGER, "info", lambda value: logged.append(str(value)))
        main._prompt_log_after(
            SimpleNamespace(operation="retrieve", step_id="route", trace_id="private"),
            SimpleNamespace(kind="chat", metadata={"payload": {"messages": [{"content": "private"}]}}),
            SimpleNamespace(content="private result"),
            SimpleNamespace(),
        )
        return {"ok": True, "result": {}, "intentions_active": []}

    monkeypatch.setattr(main, "conversation_retrieve", _fake_retrieve)
    out = await main._mentra_conversation_retrieve(
        "mentra:test", {"query": "private"}
    )

    assert out["ok"] is True
    assert len(logged) == 1
    assert "private" in logged[0]
    assert main._MENTRA_RECALL_ACTIVE.get() is False


@pytest.mark.asyncio
async def test_non_mentra_retrieve_keeps_diagnostic_error_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("diagnostic detail")

    monkeypatch.setattr(main, "_run_retrieve", _raise)
    main._LAST_CALLS.clear()
    with pytest.raises(HTTPException):
        await main.conversation_retrieve(
            "integrity:test",
            {"query": "fictional", "queries": [{"role": "user", "content": "fictional"}]},
        )

    assert main._LAST_CALLS[-1]["error"] == "RuntimeError: diagnostic detail"


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_sillytavern_floor_after_memorize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("integrity:chat-1", 10, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {
                "digest_cursor": 10,
                "last_memorize_at": "2026-05-01T00:00:00+00:00",
                "memory_cache": [],
                "intentions_active": [],
            },
            None,
            db_path,
        ),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "msg_12",
        "query": "msg_12",
        "history": [
            {"role": "user", "content": f"msg_{idx:02d}"}
            for idx in range(1, 13)
        ],
        "build_turn_prompt": True,
    }

    out = await main.conversation_retrieve("integrity:chat-1", payload)
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_12" in turn_prompt
    assert "msg_05" in turn_prompt
    assert "msg_04" not in turn_prompt


@pytest.mark.asyncio
async def test_conversation_retrieve_does_not_consume_prior_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 0, "last_memorize_at": None},
            None,
            db_path,
        ),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {
            "ok": True,
            "result": {},
            "conversation_id": conversation_id,
            "prior_context": "APImw memory line",
            "intentions_active": [],
        }

    def _write_state(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], Path]:
        raise AssertionError("conversation_retrieve must not consume prior_context")

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)
    monkeypatch.setattr(main, "_write_conversation_state", _write_state)

    out = await main.conversation_retrieve(
        "integrity:chat-1",
        {
            "user": {"user_id": "u1", "soul_id": "Echo"},
            "message": "hello",
            "query": "hello",
            "history": [{"role": "user", "content": "hello"}],
            "build_turn_prompt": True,
        },
    )

    assert "APImw memory line" in str(out.get("turn_user_prompt") or "")


@pytest.mark.asyncio
async def test_conversation_retrieve_sillytavern_floor_is_not_a_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("integrity:chat-1", 2, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 2, "last_memorize_at": "2026-05-01T00:00:00+00:00"},
            None,
            db_path,
        ),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "msg_12",
        "query": "msg_12",
        "history": [
            {"role": "user", "content": f"msg_{idx:02d}"}
            for idx in range(1, 13)
        ],
        "build_turn_prompt": True,
    }

    out = await main.conversation_retrieve("integrity:chat-1", payload)
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_04" in turn_prompt
    assert "msg_12" in turn_prompt


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_whatsapp_floor_after_memorize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 10, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 10, "last_memorize_at": "2026-05-01T00:00:00+00:00"},
            None,
            db_path,
        ),
    )
    loaded_source_ids: list[str] = []

    def _fake_load_current_whatsapp_history_from_source(
        conversation_id: str,
        *_a: object,
        **_k: object,
    ) -> list[dict[str, object]]:
        loaded_source_ids.append(conversation_id)
        return [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": f"msg_{idx:02d}",
                "source_conversation_index": idx,
            }
            for idx in range(12)
        ]

    monkeypatch.setattr(main, "_load_current_whatsapp_history_from_source", _fake_load_current_whatsapp_history_from_source)

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "current message",
        "query": "current message",
        "history": [],
        "build_turn_prompt": True,
        "load_source_history": True,
        "is_live_turn": True,
        "user_name": "Marcos",
        "chat_name": "Marcos",
        "chat_type": "dm",
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228@s.whatsapp.net", payload)
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert loaded_source_ids == ["whatsapp:dm:15133278228@s.whatsapp.net"]
    assert out["conversation_id"] == "whatsapp:dm:15133278228@s.whatsapp.net"
    assert "My WhatsApp Conversations:" in turn_prompt
    assert "My SillyTavern Conversations:" not in turn_prompt
    assert "[dm][Marcos] \u2190 current chat" in turn_prompt
    assert "[Marcos] msg_11" in turn_prompt
    assert "msg_04" in turn_prompt
    assert "msg_03" not in turn_prompt
    assert "msg_11" in turn_prompt
    assert [row["content"] for row in out.get("turn_history") or []] == [f"msg_{idx:02d}" for idx in range(4, 12)]
    safe = captured["safe"]
    assert isinstance(safe, dict)
    assert safe["user"]["conversation_id"] == "whatsapp:dm:15133278228@s.whatsapp.net"
    query_text = "\n".join(
        str((query.get("content") or {}).get("text") or "")
        for query in safe.get("queries") or []
        if isinstance(query, dict)
    )
    assert "My WhatsApp Conversations:" in query_text
    assert "My SillyTavern Conversations:" not in query_text
    assert "[dm][Marcos] \u2190 current chat" in query_text
    assert "msg_04" in query_text
    assert "msg_03" not in query_text
    assert "[Marcos] current message ..." in query_text


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_whatsapp_floor_without_memorize_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:group:g@g.us:sender@lid", 0, None),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 0, "last_memorize_at": None},
            None,
            db_path,
        ),
    )

    def _fake_load_current_whatsapp_history_from_source(*_a: object, **_k: object) -> list[dict[str, object]]:
        return [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Familia",
                "content": f"msg_{idx:02d}",
                "source_conversation_index": idx,
            }
            for idx in range(12)
        ]

    monkeypatch.setattr(main, "_load_current_whatsapp_history_from_source", _fake_load_current_whatsapp_history_from_source)
    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "current message",
        "query": "current message",
        "history": [],
        "build_turn_prompt": True,
        "load_source_history": True,
        "is_live_turn": True,
        "chat_name": "Familia",
        "chat_type": "group",
    }

    out = await main.conversation_retrieve("whatsapp:group:g@g.us:sender@lid", payload)
    turn_history = out.get("turn_history") or []
    assert [row["content"] for row in turn_history] == [f"msg_{idx:02d}" for idx in range(4, 12)]
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_04" in turn_prompt
    assert "msg_03" not in turn_prompt


def test_filter_current_whatsapp_history_accepts_received_at_for_active_since() -> None:
    rows = [
        {
            "content": "old",
            "received_at": "2026-04-30T23:59:59+00:00",
        },
        {
            "content": "kept",
            "received_at": "2026-05-01T00:00:00+00:00",
        },
    ]

    filtered = main._filter_current_whatsapp_history_for_soul(
        "whatsapp:dm:15133278228",
        "Echo",
        rows,
        active_since=datetime(2026, 5, 1, tzinfo=UTC).timestamp(),
    )

    assert [row["content"] for row in filtered] == ["kept"]


def test_cross_tail_exclusion_matches_whatsapp_group_sender_aliases() -> None:
    key = main._cross_history._source_conversation_key
    assert key("whatsapp:group:123-456@g.us:111@lid") == "whatsapp:group:123-456@g.us"
    assert key("whatsapp:group:123-456@g.us:222@lid") == "whatsapp:group:123-456@g.us"


@pytest.mark.asyncio
async def test_conversation_retrieve_uses_live_message_to_trigger_floor_without_duplication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 11, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 11, "last_memorize_at": "2026-05-01T00:00:00+00:00"},
            None,
            db_path,
        ),
    )

    def _fake_load_current_whatsapp_history_from_source(
        conversation_id: str,
        *_a: object,
        **_k: object,
    ) -> list[dict[str, object]]:
        assert conversation_id == "whatsapp:dm:15133278228"
        return [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": f"msg_{idx:02d}",
                "source_conversation_index": idx,
            }
            for idx in range(12)
        ] + [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": "live text",
                "source_conversation_index": 12,
                "source_message_id": "live-id",
            }
        ]

    monkeypatch.setattr(main, "_load_current_whatsapp_history_from_source", _fake_load_current_whatsapp_history_from_source)
    monkeypatch.setattr(main, "_load_cross_tail_from_sources", lambda *_a, **_k: [])

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "live text",
        "query": "live text",
        "history": [],
        "build_turn_prompt": True,
        "load_source_history": True,
        "is_live_turn": True,
        "external_message_id": "live-id",
        "chat_name": "Marcos",
        "chat_type": "dm",
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_05" in turn_prompt
    assert "msg_04" not in turn_prompt
    assert "msg_11" in turn_prompt
    assert [row["content"] for row in out.get("turn_history") or []] == [f"msg_{idx:02d}" for idx in range(5, 12)]
    assert "New Message:\nlive text" in turn_prompt


@pytest.mark.asyncio
async def test_conversation_retrieve_preserves_source_indexes_for_primary_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:15133278228", 243, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 243, "last_memorize_at": "2026-05-01T00:00:00+00:00"},
            None,
            db_path,
        ),
    )

    source_indexes = [207, 208, 209, 219, 220, 239, 240, 242, 243, 266, 287]

    def _fake_load_current_whatsapp_history_from_source(
        conversation_id: str,
        *_a: object,
        **_k: object,
    ) -> list[dict[str, object]]:
        assert conversation_id == "whatsapp:dm:15133278228"
        return [
            {
                "role": "user",
                "speaker": "Marcos",
                "chat_name": "Marcos",
                "content": f"msg_{idx}",
                "source_conversation_index": idx,
                "source_message_id": f"id-{idx}",
            }
            for idx in source_indexes
        ]

    monkeypatch.setattr(main, "_load_current_whatsapp_history_from_source", _fake_load_current_whatsapp_history_from_source)
    monkeypatch.setattr(main, "_load_cross_tail_from_sources", lambda *_a, **_k: [])

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "msg_287",
        "query": "msg_287",
        "history": [],
        "build_turn_prompt": True,
        "load_source_history": True,
        "is_live_turn": True,
        "external_message_id": "id-287",
        "chat_name": "Marcos",
        "chat_type": "dm",
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)

    assert [row["content"] for row in out.get("turn_history") or []] == [
        "msg_219",
        "msg_220",
        "msg_239",
        "msg_240",
        "msg_242",
        "msg_243",
        "msg_266",
    ]
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_219" in turn_prompt
    assert "msg_266" in turn_prompt
    assert "New Message:\nmsg_287" in turn_prompt


@pytest.mark.asyncio
async def test_conversation_retrieve_omits_whatsapp_floor_when_no_new_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor, last_memorize_at) VALUES (?, ?, ?)",
            ("whatsapp:dm:19990000001", 11, "2026-05-01T00:00:00+00:00"),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {**_retrieve_state_row(), "digest_cursor": 11, "last_memorize_at": "2026-05-01T00:00:00+00:00"},
            None,
            db_path,
        ),
    )
    monkeypatch.setattr(
        main,
        "_load_current_whatsapp_history_from_source",
        lambda *_a, **_k: [
            {
                "role": "user",
                "content": f"msg_{idx:02d}",
                "source_conversation_index": idx,
            }
            for idx in range(12)
        ],
    )
    monkeypatch.setattr(
        main,
        "_load_cross_tail_from_sources",
        lambda *_a, **_k: [
            {
                "conversation_id": "whatsapp:group:fictional-group",
                "role": "unknown",
                "speaker": "GuestSpeaker",
                "chat_name": "Fictional Group",
                "content": "cross chat message",
                "source_label": "whatsapp:group",
                "received_at": "2026-05-08T11:00:01+00:00",
                "source_conversation_index": 1,
            }
        ],
    )

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "current message",
        "query": "current message",
        "history": [],
        "build_turn_prompt": True,
        "load_source_history": True,
        "is_live_turn": True,
        "user_name": "PhoneName",
        "chat_name": "PhoneName",
        "chat_type": "dm",
    }

    out = await main.conversation_retrieve("whatsapp:dm:19990000001", payload)
    turn_prompt = str(out.get("turn_user_prompt") or "")
    assert "msg_04" not in turn_prompt
    assert "msg_11" not in turn_prompt
    assert "My WhatsApp Conversations:" in turn_prompt
    assert "My SillyTavern Conversations:" not in turn_prompt
    assert "[dm][PhoneName] \u2190 current chat" in turn_prompt
    assert "[user] current message" not in turn_prompt
    assert "[PhoneName] current message" in turn_prompt
    assert "[group][Fictional Group]" in turn_prompt
    assert "[GuestSpeaker] cross chat message" in turn_prompt
    assert "current message" in turn_prompt
    safe = captured["safe"]
    assert isinstance(safe, dict)
    query_text = "\n".join(
        str((query.get("content") or {}).get("text") or "")
        for query in safe.get("queries") or []
        if isinstance(query, dict)
    )
    assert "My WhatsApp Conversations:" in query_text
    assert "My SillyTavern Conversations:" not in query_text
    assert "[dm][PhoneName] \u2190 current chat" in query_text
    assert "[PhoneName] current message ..." in query_text
    assert "[group][Fictional Group]" in query_text
    assert "[GuestSpeaker] cross chat message" in query_text


@pytest.mark.asyncio
async def test_conversation_retrieve_does_not_persist_current_user_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieve must not recreate the removed local chat warehouse table."""
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor) VALUES (?, ?)",
            ("cid-current", 0),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "current message",
        "query": "current message",
        "user_name": "Alice",
        "history": [{"role": "user", "content": "prior message"}],
        "queries": [{"role": "message", "content": {"text": "current message"}}],
    }

    out = await main.conversation_retrieve("cid-current", payload)
    assert out["ok"] is True

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        has_messages_table = _messages_table_exists(con)
    finally:
        con.close()

    assert has_messages_table is False


@pytest.mark.asyncio
async def test_conversation_retrieve_preserves_saved_sillytavern_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = str(tmp_path / "fictional-workspace")
    monkeypatch.setitem(main._CONFIG, "claude_code_workspace", workspace)
    db_path = tmp_path / "Echo.db"
    storage_dir = tmp_path / "resources"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(main, "_get_storage_dir", lambda *_a, **_k: storage_dir)

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "latest",
        "query": "latest",
        "chat_name": "Echo",
        "build_turn_prompt": True,
        "history": [
            {"role": "user", "name": "TestOwner", "content": "m1"},
            {"role": "assistant", "name": "Echo", "content": "a1"},
        ],
        "queries": [{"role": "message", "content": {"text": "latest"}}],
    }

    conversation_sources.persist_sillytavern_history_snapshot(
        storage_dir=storage_dir, user_id="u1", soul_id="Echo", conversation_id="integrity:chat-1",
        history=[{"role": "user", "name": "TestOwner", "content": "actually saved"}],
    )
    out = await main.conversation_retrieve("integrity:chat-1", payload)
    assert out["ok"] is True
    assert f"- attachment: absolute path inside {workspace}/" in out["turn_system_prompt"]

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        has_messages_table = _messages_table_exists(con)
    finally:
        con.close()
    assert has_messages_table is False

    snapshot_rows = conversation_sources.load_sillytavern_tail(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:chat-1",
        since_cursor=-1,
        recent_fallback_messages=0,
    )
    assert [row["content"] for row in snapshot_rows] == ["actually saved"]


@pytest.mark.asyncio
async def test_conversation_retrieve_includes_sillytavern_cross_tail_from_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    storage_dir = tmp_path / "resources"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor) VALUES (?, ?)",
            ("whatsapp:dm:15133278228", 0),
        )
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor) VALUES (?, ?)",
            ("integrity:other-chat", 0),
        )
        con.commit()
    finally:
        con.close()

    conversation_sources.persist_sillytavern_history_snapshot(
        storage_dir=storage_dir,
        user_id="u1",
        soul_id="Echo",
        conversation_id="integrity:other-chat",
        history=[{"role": "assistant", "name": "Echo", "content": "st-other-msg"}],
        chat_name="Echo",
    )

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(main, "_get_storage_dir", lambda *_a, **_k: storage_dir)

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "hello",
        "query": "hello",
        "history": [{"role": "user", "content": "hello"}],
    }

    out = await main.conversation_retrieve("whatsapp:dm:15133278228", payload)
    assert out["ok"] is True
    safe = captured["safe"]
    assert isinstance(safe, dict)
    cross_text = str(safe.get("_cross_conversation_history") or "")
    assert "My SillyTavern Conversations:" in cross_text
    assert "st-other-msg" in cross_text


@pytest.mark.asyncio
async def test_conversation_retrieve_preserves_caller_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.execute(
            "INSERT INTO conversations (conversation_id, digest_cursor) VALUES (?, ?)",
            ("cid-current", 0),
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (_retrieve_state_row(), None, db_path),
    )
    monkeypatch.setattr(
        main,
        "_load_cross_tail_from_sources",
        lambda *_a, **_k: [
            {
                "conversation_id": "whatsapp:dm:other",
                "role": "assistant",
                "speaker": "Echo",
                "chat_name": "Marcos",
                "content": "wa-2",
                "source_label": "whatsapp:dm",
                "received_at": "2026-05-08T11:00:01+00:00",
                "source_conversation_index": 1,
            }
        ],
    )

    captured: dict[str, object] = {}

    async def _fake_run_retrieve(safe: dict[str, object], *, conversation_id: str | None = None, anchor_context: str | None = None, service=None) -> dict[str, object]:
        captured["safe"] = safe
        return {"ok": True, "result": {}, "conversation_id": conversation_id, "intentions_active": []}

    monkeypatch.setattr(main, "_run_retrieve", _fake_run_retrieve)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo"},
        "message": "hello from st",
        "query": "hello from st",
        "history": [{"role": "user", "content": "hello from st"}],
        "queries": [
            {"role": "cross_conversation", "content": {"text": "existing"}},
            {"role": "message", "content": {"text": "hello from st"}},
        ],
    }

    out = await main.conversation_retrieve("cid-current", payload)

    assert out["ok"] is True
    safe = captured["safe"]
    assert isinstance(safe, dict)
    queries = safe.get("queries")
    assert queries == payload["queries"]


@pytest.mark.asyncio
async def test_conversation_turn_does_not_persist_messages_to_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"ok",'
                '"response_target":"respond","response":"assistant says hi"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "cid-turn"},
        "message": "hello",
        "user_name": "Alice",
        "chat_name": "Alice",
        "chat_type": "dm",
        "history": [{"role": "user", "content": "hello"}],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    out = await main.conversation_turn("cid-turn", payload)

    assert out["ok"] is True
    assert out["response"] == "assistant says hi"

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        has_messages_table = _messages_table_exists(con)
    finally:
        con.close()

    assert has_messages_table is False


@pytest.mark.asyncio
async def test_conversation_turn_does_not_publish_unsaved_sillytavern_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"ok",'
                '"response_target":"respond","response":"current soul"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    captured: dict[str, object] = {}

    def _fake_persist_snapshot(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_retrieve_apimw_enabled_from_cfg", lambda *_a, **_k: False)
    monkeypatch.setattr(main._conversation_sources, "persist_sillytavern_history_snapshot", _fake_persist_snapshot)

    payload = {
        "user": {"user_id": "u1", "soul_id": "TestSoul", "conversation_id": "integrity:chat"},
        "message": "current user",
        "message_ts_ms": 1_797_680_000_000,
        "message_source_id": "16",
        "user_name": "TestOwner",
        "chat_name": "TestSoul",
        "chat_type": "dm",
        "history": [{"role": "soul", "content": "prior soul", "name": "TestSoul", "source_message_id": "15"}],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    out = await main.conversation_turn("integrity:chat", payload)

    assert out["ok"] is True
    assert captured == {}


@pytest.mark.asyncio
async def test_conversation_turn_keeps_response_when_chat_name_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """respond no longer depends on chat_name matching."""
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"answering",'
                '"response_target":"respond","response":"hi Alice"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "cid-turn"},
        "message": "hey",
        "user_name": "Bob",
        "chat_name": "Bob",
        "chat_type": "dm",
        "history": [],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    out = await main.conversation_turn("cid-turn", payload)

    assert out["ok"] is True
    assert out["response"] == "hi Alice"
    assert out["response_target"] == "respond"

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        has_messages_table = _messages_table_exists(con)
    finally:
        con.close()
    assert has_messages_table is False


@pytest.mark.asyncio
async def test_conversation_turn_private_response_not_persisted_in_origin_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"ok",'
                '"response_target":"private","response":"private note to Marcos"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)

    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri", "conversation_id": "whatsapp:dm:Contact A"},
        "message": "Hello Siri.",
        "user_name": "Contact A",
        "chat_name": "Contact A",
        "chat_type": "dm",
        "history": [],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    out = await main.conversation_turn("whatsapp:dm:Contact A", payload)
    assert out["ok"] is True
    assert out["response_target"] == "private"
    assert out["response"] == "private note to Marcos"

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        has_messages_table = _messages_table_exists(con)
    finally:
        con.close()

    assert has_messages_table is False


@pytest.mark.asyncio
async def test_conversation_turn_observe_mode_forbids_public_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    captured: dict[str, str] = {}

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **kwargs) -> str:
            captured["system_prompt"] = str(kwargs.get("system_prompt") or "")
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"watching",'
                '"response_target":null,"response":""}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri", "conversation_id": "whatsapp:group:familia"},
        "message": "Siri is listening.",
        "chat_name": "Household Group",
        "chat_type": "group",
        "history": [],
        "allow_public_response": False,
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    out = await main.conversation_turn("whatsapp:group:familia", payload)

    assert out["ok"] is True
    assert out["response_target"] == "observe"
    assert out["response"] == ""
    assert '"response_target": null | "private"' in captured["system_prompt"]
    assert '"respond"' not in captured["system_prompt"]
    assert "activity_recap" not in captured["system_prompt"]


@pytest.mark.asyncio
async def test_conversation_turn_does_not_retry_parse_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, *_args, **_kwargs) -> str:
            self.calls += 1
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"malformed"},'
                '"response_target":"respond","response":"assistant says hi"}'
            )

    svc = _FakeSvc()

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: svc)
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "cid-turn"},
        "message": "hello",
        "user_name": "Alice",
        "chat_name": "Alice",
        "chat_type": "dm",
        "history": [{"role": "user", "content": "hello"}],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    with pytest.raises(HTTPException, match="turn contract parse failure"):
        await main.conversation_turn("cid-turn", payload)

    assert svc.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("response_identity", ["Roleplay explorer.", "Inspector identity.", ""])
@pytest.mark.parametrize("api_response", [False, True])
async def test_conversation_turn_keeps_response_identity_out_of_native_continuation(tmp_path, monkeypatch, response_identity, api_response):
    workspace = str(tmp_path / "fictional-workspace")
    monkeypatch.setitem(main._CONFIG, "claude_code_workspace", workspace)
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "sillytavern:identity-boundary"
    narrative = "I am the real shared fictional Soul."
    main._write_conversation_state(cid, **scope, updates={})
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        con.row_factory = sqlite3.Row
        soul_summaries.write_live(con, kind="narrative_self", summary=narrative)

    class Service(AnchorService):
        _claude_code = True

        def __init__(self):
            self.calls = []

        async def chat(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            contract = {"working_thought": None, "annulments": [], "rehearsal": "Fictional task.",
                        "response_target": "respond", "response": "A fictional reply."}
            if kwargs["op"] == "turn":
                contract["continue_reason"] = "Finish the fictional task."
            else:
                contract.update(response_target=None, response="", activity_recap="I finished the fictional task.")
            return json.dumps(contract)

    svc = Service()
    reply_svc = Service()
    reply_svc._claude_code = not api_response
    queued = []
    native_queue = main._queue_free_turn_chain

    def capture_queue(**kwargs):
        queued.append(kwargs)
        return native_queue(**kwargs)

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **kw: reply_svc if kw.get("operation") == "st_reply" else svc)
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_kw: {})
    monkeypatch.setattr(main, "_prepare_auto_memorize", lambda *_a, **_kw: (0, None))
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "_queue_free_turn_chain", capture_queue)
    monkeypatch.setitem(main._CONFIG, "retrieve", {"apimw_enabled": False})
    monkeypatch.setitem(main._CONFIG, "claude_code", True)
    before = set(main._BACKGROUND_TASKS)
    out = await main.conversation_turn(cid, {
        "user": scope, "message": "Inspect the fictional garden.", "chat_name": "Fictional garden",
        **({"soul_card": "Roleplay explorer."} if response_identity else {}),
        "prompt_override_payload": {"user_prompt": "Inspect the fictional garden.",
                                    "system_prompt": response_identity, "memory_cache": [],
                                    "retrieve_rag": {"items": [], "categories": [], "resources": []}},
    })
    await asyncio.gather(*(main._BACKGROUND_TASKS - before))
    assert out["continuation_queued"] is True
    assert len(queued) == 1 and queued[0]["soul_card"] == narrative
    response = reply_svc.calls[0]
    continuation = svc.calls[0] if api_response else reply_svc.calls[1]
    if response_identity:
        assert response[1]["system_prompt"] == response_identity
        assert response_identity not in continuation[1]["system_prompt"]
    else:
        assert narrative in response[1]["system_prompt"]
        assert f"- attachment: absolute path inside {workspace}/" in response[1]["system_prompt"]
    assert narrative in continuation[1]["system_prompt"]
    assert f"- attachment: absolute path inside {workspace}/" in continuation[1]["system_prompt"]
    if api_response:
        assert "session_id" not in response[1]
        assert continuation[1]["session_id"]
        assert "resume_session_id" not in continuation[1]
        assert "Inspect the fictional garden." in continuation[0]
        assert "A fictional reply." in continuation[0]
    else:
        assert continuation[1]["resume_session_id"] == response[1]["session_id"]
        assert continuation[1]["resume_session_id"]
    assert "Finish the fictional task." in continuation[0]
    assert "TestOwner::TestSoul" not in main._FREE_TURN_INFLIGHT


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_session", ["session-123", None])
async def test_free_turn_chain_caps_at_three_without_direct_memorize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_session: str | None,
) -> None:
    db_path = tmp_path / "SoulTest.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)

    class _FakeSvc(AnchorService):
        def __init__(self) -> None:
            self.chat_calls: list[dict[str, object]] = []

        async def chat(self, *_args, **kwargs) -> str:
            self.chat_calls.append(dict(kwargs))
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"continued",'
                '"response_target":null,"response":"",'
                '"activity_recap":"I continued the task.",'
                '"continue_reason":"task"}'
            )

        async def memorize(self, **_kwargs) -> dict[str, object]:
            raise AssertionError("free-turn continuation must not bypass the normal memorize trigger")

    svc = _FakeSvc()
    try:
        await main._run_free_turn_chain(
            marker="TestOwner::TestSoul",
            service=svc,
            user_id="TestOwner",
            soul_id="TestSoul",
            conversation_id="whatsapp:dm:fictional-sender",
            session_id=existing_session,
            initial_reason="task",
            initial_contract={
                "response_target": "listen",
                "response": "",
                "rehearsal": "starting",
            },
            safe_payload={},
            soul_card=None,
        )
    finally:
        main._FREE_TURN_INFLIGHT.clear()

    assert len(svc.chat_calls) == 3
    if existing_session:
        assert all(call["resume_session_id"] == existing_session for call in svc.chat_calls)
    else:
        created = svc.chat_calls[0]["session_id"]
        assert created and "resume_session_id" not in svc.chat_calls[0]
        assert all(call["resume_session_id"] == created for call in svc.chat_calls[1:])
    assert all("first-person activity recap" in str(call["system_prompt"]) for call in svc.chat_calls)

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM activity_messages ORDER BY source_conversation_index").fetchall()
    finally:
        con.close()

    assert [row["content"] for row in rows] == [
        "I continued the task.",
        "I continued the task.",
        "I continued the task.",
    ]
    assert {row["conversation_id"] for row in rows} == {"activity:dm:Claude Code"}


@pytest.mark.asyncio
async def test_free_turn_chain_applies_annulments(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeSvc(AnchorService):
        anchors = {"soul": "I paint coastal sketches.", "user": "My human prefers early walks."}

        async def chat(self, *_args, **_kwargs) -> str:
            assert _kwargs["system_prompt"].count(self.anchors["soul"]) == 1
            assert _kwargs["system_prompt"].count(self.anchors["user"]) == 1
            return (
                '{"working_thought":null,"annulments":['
                '{"intention_id":"finish-task","status":"completed"}],'
                '"rehearsal":"done","response_target":null,"response":"",'
                '"activity_recap":"I finished the task.","continue_reason":null}'
            )

    async def _apply(**kwargs: Any) -> list[str]:
        captured.append(kwargs)
        return ["memory-1"]

    monkeypatch.setattr(main, "_apply_free_turn_annulments", _apply)
    try:
        await main._run_free_turn_chain(
            marker="fictional::soul",
            service=_FakeSvc(),
            user_id="Fictional User",
            soul_id="Fictional Soul",
            conversation_id="chat:fictional",
            session_id="session-fictional",
            initial_reason="task",
            initial_contract={"response_target": "listen", "response": ""},
            safe_payload={},
            soul_card=None,
        )
    finally:
        main._FREE_TURN_INFLIGHT.clear()

    assert len(captured) == 1
    assert captured[0]["annulments"] == [
        {"intention_id": "finish-task", "status": "completed", "note": ""}
    ]


@pytest.mark.asyncio
async def test_free_turn_setup_failure_releases_existing_marker(monkeypatch):
    marker = "TestOwner::TestSoul"
    main._FREE_TURN_INFLIGHT.add(marker)

    class Service(AnchorService):
        def _get_database(self):
            raise RuntimeError("anchor read failed")

        async def chat(self, *args, **kwargs):
            pytest.fail("setup failed before generation")

    await main._run_free_turn_chain(
        marker=marker, service=Service(), user_id="TestOwner", soul_id="TestSoul",
        conversation_id="chat:fictional", session_id="test-session", initial_reason="sketch",
        initial_contract={}, safe_payload={}, soul_card=None,
    )
    assert marker not in main._FREE_TURN_INFLIGHT


@pytest.mark.parametrize("surface", ["shared", "turn"])
@pytest.mark.parametrize("failure", [None, "state", "second_memory"])
def test_annulment_memory_and_state_commit_together(monkeypatch, tmp_path, request, surface, failure):
    from sqlalchemy import event

    path = tmp_path / "fictional.db"
    scope = {"user_id": "Fictional User", "soul_id": "Fictional Soul"}
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: path)
    service = main.MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": f"sqlite:///{path}"}},
        user_config={"model": main.STUserModel, "user_name": scope["user_id"]},
    )
    request.addfinalizer(service.database.close)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_args, **_kwargs: service)
    returned_row_factories = []
    event.listen(service.database._sessions.engine, "checkin",
        lambda connection, _record: returned_row_factories.append(connection.row_factory))
    monkeypatch.setattr(service, "graph_delete_memories", lambda *_args, **_kwargs:
        pytest.fail("Atomic rollback must not depend on a cleanup delete"))
    intentions = [{"id": "first", "text": "Sketch a fictional coast"},
                  {"id": "second", "text": "Learn fictional tides"}]
    before, _ = main._write_conversation_state("chat:fictional", **scope, updates={
        "intentions_active": intentions, "memory_cache": ["old thought"],
        "prior_context": [{"id": "old-memory"}], "apimw_subconscious_insight": "old insight",
        "undo_snapshot": {"turn_id": "old-turn"},
    })
    prepared = [{"intention_id": item["id"], "summary": f"Completed {item['id']}",
                 "embedding": [1.0], "happened_at": datetime.now(UTC)} for item in intentions]
    with sqlite3.connect(path) as con:
        if failure == "state":
            con.execute("CREATE TRIGGER reject_state BEFORE UPDATE OF intentions_active ON soul_state BEGIN SELECT RAISE(ABORT, 'fictional state failure'); END")
        elif failure == "second_memory":
            con.execute("CREATE TRIGGER reject_memory BEFORE INSERT ON memory_items WHEN NEW.summary = 'Completed second' BEGIN SELECT RAISE(ABORT, 'fictional memory failure'); END")

    def save():
        if surface == "shared":
            return main._save_actual_annulments(service=service, **scope, conversation_id="chat:fictional",
                current_intentions=intentions, annulment_ids=["first", "second"], prepared=prepared)
        state, _, ids = main._turn_state_write("chat:fictional", scope["user_id"], scope["soul_id"],
            "new thought", ["first", "second"], [], svc=service, scope=scope, prepared_annulments=prepared)
        assert state["undo_snapshot"]["annulment_memory_ids"] == ids
        return ids

    if failure:
        with pytest.raises(Exception, match="fictional .* failure"):
            save()
    else:
        ids = save()
        assert len(ids) == 2
        assert save() == []
    with main._sqlite_connect(path) as con:
        con.row_factory = sqlite3.Row
        after = main._conversation_state_from_row(main._conversation_state_row(con, "chat:fictional"))
        after.update(main._soul_state.read(con))
        assert con.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0] == (0 if failure else 2)
        assert con.execute("SELECT COUNT(*) FROM memory_items_fts").fetchone()[0] == (0 if failure else 2)
    if failure:
        assert after == before
        with sqlite3.connect(path) as con:
            con.execute("DROP TRIGGER IF EXISTS reject_state")
            con.execute("DROP TRIGGER IF EXISTS reject_memory")
        assert len(save()) == 2
        with sqlite3.connect(path) as con:
            assert [row[0] for row in con.execute("SELECT memory_ref FROM memory_items ORDER BY memory_ref")] == [1, 2]
    else:
        assert after["intentions_active"] == []
        if surface == "turn":
            assert after["memory_cache"] == ["old thought", "new thought", "new thought"]
            assert after["prior_context"] is None
    assert returned_row_factories and all(factory is None for factory in returned_row_factories)


@pytest.mark.parametrize("origin,label", [
    ("whatsapp:group:fictional", "[group][fictional]"),
    ("whatsapp:group:fictional\nInjected", "[group][fictional Injected]"),
    ("sillytavern:fictional\u2028Injected", "[dm][fictional Injected]"),
])
def test_free_turn_prompt_uses_observe_for_listen_only_policy(origin, label) -> None:
    prompt = main._free_turn._build_free_turn_prompt(
        reason="research",
        continuation_index=1,
        origin_conversation_id=origin,
    )

    assert f"after the live turn from {label}." in prompt.splitlines()[0]
    assert '"response_target": null | "private"' in prompt
    assert "Previous turn outcome" not in prompt
    assert "Do not use listen/respond" not in prompt


def test_parse_free_turn_contract_requires_private_response_or_activity_recap() -> None:
    parsed = main._parse_free_turn_contract(
        '{"response":"","response_target":null,"working_thought":null,"annulments":[],"rehearsal":"worked",'
        '"activity_recap":"I worked on the task."}',
    )
    assert parsed["response_target"] == "observe"

    with pytest.raises(ValueError, match="private response or activity_recap"):
        main._parse_free_turn_contract(
            '{"response":"","response_target":null,"working_thought":null,"annulments":[],"rehearsal":"worked"}',
        )
    with pytest.raises(ValueError, match="observe\\|private"):
        main._parse_free_turn_contract(
            '{"response":"public","response_target":"respond","working_thought":null,"annulments":[],'
            '"rehearsal":"worked","activity_recap":"I worked on the task."}',
        )


def test_public_turn_missing_target_with_response_defaults_to_respond() -> None:
    parsed = main._parse_turn_contract(
        '{"response":"hello","working_thought":null,"annulments":[],"rehearsal":"ready"}',
        allow_public_response=True,
    )

    assert parsed["response_target"] == "respond"
    assert parsed["response"] == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("reclaimer", ["hermes-test", "restarted-hermes"])
@pytest.mark.parametrize("stale_status", ["sent", "failed"])
async def test_whatsapp_outbound_claim_and_mark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reclaimer: str,
    stale_status: str,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)
    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(main._whatsapp_outbounds, "datetime", SimpleNamespace(now=lambda _tz: now))
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA user_version=1")

    out_id = main._insert_whatsapp_outbound(
        user_id="TestOwner",
        soul_id="TestSoul",
        origin_conversation_id="whatsapp:group:fictional@g.us:fictional@lid",
        target="respond",
        response_text="hello",
        metadata={"source": "test"},
    )

    claimed = await main.whatsapp_outbounds_claim(
        {"user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": "hermes-test", "limit": 10}
    )
    assert [row["id"] for row in claimed["outbounds"]] == [out_id]
    assert claimed["outbounds"][0]["origin_conversation_id"] == "whatsapp:group:fictional@g.us"
    assert claimed["outbounds"][0]["target_conversation_id"] == "whatsapp:group:fictional@g.us"
    assert claimed["outbounds"][0]["metadata"] == {"source": "test"}

    for elapsed in (1, 299, 300):
        now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC) + timedelta(seconds=elapsed)
        claimed_again = await main.whatsapp_outbounds_claim(
            {"user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": "hermes-test", "limit": 10}
        )
        assert claimed_again["outbounds"] == []
    now += timedelta(seconds=1)
    reclaimed = await main.whatsapp_outbounds_claim(
        {"user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": reclaimer, "limit": 10}
    )
    assert [row["id"] for row in reclaimed["outbounds"]] == [out_id]
    assert reclaimed["outbounds"][0]["claimed_by"] == reclaimer
    with sqlite3.connect(db_path) as con:
        before = con.execute("SELECT * FROM whatsapp_pending_outbounds WHERE id=?", (out_id,)).fetchone()
    with pytest.raises(HTTPException) as stale:
        await main.whatsapp_outbounds_mark({
            "user_id": "TestOwner", "soul_id": "TestSoul", "outbound_id": out_id,
            "status": stale_status, "claimed_at": claimed["outbounds"][0]["claimed_at"],
            "provider_message_id": "fictional-stale-id", "error": "Fictional old sender result",
        })
    assert stale.value.status_code == 409
    for proof in (None, "", " \t "):
        payload = {"user_id": "TestOwner", "soul_id": "TestSoul", "outbound_id": out_id, "status": "sent"}
        if proof is not None:
            payload["claimed_at"] = proof
        with pytest.raises(HTTPException) as missing:
            await main.whatsapp_outbounds_mark(payload)
        assert missing.value.status_code == 400
    for proof in (" " + reclaimed["outbounds"][0]["claimed_at"], reclaimed["outbounds"][0]["claimed_at"] + " "):
        with pytest.raises(HTTPException) as altered:
            await main.whatsapp_outbounds_mark({"user_id": "TestOwner", "soul_id": "TestSoul",
                "outbound_id": out_id, "status": "sent", "claimed_at": proof})
        assert altered.value.status_code == 409
    for scope in ({"user_id": "OtherOwner", "soul_id": "TestSoul"},
                  {"user_id": "TestOwner", "soul_id": "OtherSoul"}):
        with pytest.raises(HTTPException) as wrong_scope:
            await main.whatsapp_outbounds_mark({**scope, "outbound_id": out_id, "status": "sent",
                                                "claimed_at": reclaimed["outbounds"][0]["claimed_at"]})
        assert wrong_scope.value.status_code == 409
    with sqlite3.connect(db_path) as con:
        assert con.execute("SELECT * FROM whatsapp_pending_outbounds WHERE id=?", (out_id,)).fetchone() == before

    marked = await main.whatsapp_outbounds_mark(
        {
            "user_id": "TestOwner",
            "soul_id": "TestSoul",
            "outbound_id": out_id,
            "status": "sent",
            "claimed_at": reclaimed["outbounds"][0]["claimed_at"],
            "provider_message_id": "wa-msg-1",
        }
    )
    assert marked["outbound"]["status"] == "sent"
    assert marked["outbound"]["provider_message_id"] == "wa-msg-1"
    now += timedelta(seconds=301)
    assert (await main.whatsapp_outbounds_claim({
        "user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": reclaimer, "limit": 10,
    }))["outbounds"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["empty", "missing", "missing_table", "directory"])
async def test_whatsapp_outbound_empty_claim_does_not_create_wal_sidecars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage: str,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)

    if storage == "directory":
        db_path.mkdir()
    elif storage != "missing":
        con = sqlite3.connect(str(db_path))
        try:
            con.execute("PRAGMA journal_mode=WAL")
            if storage == "empty":
                main._ensure_whatsapp_outbounds_schema(con)
            else:
                con.execute("PRAGMA user_version=1")
        finally:
            con.close()
    before = set(tmp_path.iterdir())
    statements = []
    connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        con = connect(*args, **kwargs)
        con.set_trace_callback(statements.append)
        return con

    monkeypatch.setattr(sqlite3, "connect", traced_connect)

    claimed = await main.whatsapp_outbounds_claim(
        {"user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": "hermes-test", "limit": 10}
    )

    assert claimed["outbounds"] == []
    assert set(tmp_path.iterdir()) == before
    assert not (tmp_path / "TestSoul.db-wal").exists()
    assert not (tmp_path / "TestSoul.db-shm").exists()
    if storage == "empty":
        assert any("SELECT 1 FROM whatsapp_pending_outbounds WHERE" in sql for sql in statements)
    elif storage == "missing_table":
        assert any("SELECT 1 FROM sqlite_master" in sql for sql in statements)
    else:
        assert statements == []
    assert all(sql.startswith(("SELECT", "PRAGMA busy_timeout")) for sql in statements)


@pytest.mark.parametrize("name", ["plain.db", "Soul #% \N{LATIN SMALL LETTER E WITH ACUTE}.db"])
def test_sqlite_connect_native_modes_preserve_path_and_pragmas(tmp_path, monkeypatch, name):
    from app.db import sqlite_connect

    monkeypatch.chdir(tmp_path)
    path = Path(name)
    with pytest.raises(sqlite3.OperationalError):
        sqlite_connect(path, mode="rw")
    assert not path.exists()
    con = sqlite_connect(path)
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
        assert Path(con.execute("PRAGMA database_list").fetchone()[2]) == path.resolve()
    finally:
        con.close()
    con = sqlite_connect(path, mode="rw")
    con.close()


@pytest.mark.asyncio
async def test_whatsapp_outbound_claim_sees_committed_wal_only_row(tmp_path, monkeypatch):
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA user_version=1")
    out_id = main._insert_whatsapp_outbound(
        user_id="TestOwner", soul_id="TestSoul", origin_conversation_id="whatsapp:dm:fictional",
        target="respond", response_text="fictional reply",
    )
    writer = main._sqlite_connect(db_path)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE whatsapp_pending_outbounds SET status='sent' WHERE id=?", (out_id,))
        writer.commit()
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        writer.execute("UPDATE whatsapp_pending_outbounds SET status='pending' WHERE id=?", (out_id,))
        writer.commit()
        assert db_path.with_name(db_path.name + "-wal").stat().st_size > 0
        claimed = await main.whatsapp_outbounds_claim(
            {"user_id": "TestOwner", "soul_id": "TestSoul", "claimed_by": "hermes-test"}
        )
        assert [row["id"] for row in claimed["outbounds"]] == [out_id]
        assert claimed["outbounds"][0]["status"] == "claimed"
    finally:
        writer.close()


def test_whatsapp_outbound_claim_deleted_db_does_not_recreate(tmp_path, monkeypatch):
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA user_version=1")
    main._insert_whatsapp_outbound(
        user_id="TestOwner", soul_id="TestSoul", origin_conversation_id="whatsapp:dm:fictional",
        target="respond", response_text="fictional reply",
    )
    connect = main._whatsapp_outbounds.sqlite_connect

    def delete_before_claim(path, **kwargs):
        path.unlink()
        return connect(path, **kwargs)

    monkeypatch.setattr(main._whatsapp_outbounds, "sqlite_connect", delete_before_claim)
    with pytest.raises(sqlite3.OperationalError) as exc:
        main._claim_whatsapp_outbounds(user_id="TestOwner", soul_id="TestSoul", claimed_by="hermes-test")
    assert exc.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN
    assert not db_path.exists()


@pytest.mark.parametrize("operation", ["insert", "mark"])
@pytest.mark.parametrize("deleted_before_open", [False, True])
def test_whatsapp_outbound_writes_never_create_missing_db(tmp_path, monkeypatch, operation, deleted_before_open):
    db_path = tmp_path / "MissingSoul.db"
    if deleted_before_open:
        with sqlite3.connect(db_path) as con:
            con.execute("PRAGMA user_version=1")
    before = set(tmp_path.iterdir()) - {db_path}
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    if deleted_before_open:
        connect = main._whatsapp_outbounds.sqlite_connect
        def delete_before_open(path, **kwargs):
            path.unlink()
            return connect(path, **kwargs)
        monkeypatch.setattr(main._whatsapp_outbounds, "sqlite_connect", delete_before_open)
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    with pytest.raises(sqlite3.OperationalError) as error:
        if operation == "insert":
            main._insert_whatsapp_outbound(**scope, origin_conversation_id="whatsapp:dm:fictional",
                                          target="respond", response_text="Fictional reply")
        else:
            main._mark_whatsapp_outbound(**scope, outbound_id="fictional-absent", status="sent",
                                        claimed_at="2026-01-01T00:00:00+00:00")
    assert error.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN
    assert not db_path.exists() and set(tmp_path.iterdir()) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("annulment_error", [None, TimeoutError, sqlite3.OperationalError])
@pytest.mark.parametrize("conversation_id", ["whatsapp:dm:fictional", "sillytavern:chat-1"])
async def test_free_turn_chain_queues_whatsapp_outbound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    annulment_error,
    conversation_id,
) -> None:
    db_path = tmp_path / "fictional.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)
    scheduled, calls = [], []
    marker = "TestOwner::TestSoul"
    monkeypatch.setattr(main, "_FREE_TURN_INFLIGHT", {marker})
    monkeypatch.setattr(main, "_schedule_free_turn_follow_up", lambda **kwargs: scheduled.append(kwargs))

    async def apply_annulments(**_kwargs):
        if annulment_error:
            raise annulment_error("Fictional intention bookkeeping failure")
        return ["memory-1"]

    monkeypatch.setattr(main, "_apply_free_turn_annulments", apply_annulments)

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            calls.append(True)
            return (
                '{"working_thought":null,"annulments":['
                '{"intention_id":"finish-task","status":"completed"}],"rehearsal":"continued",'
                '"response_target":"private","response":"I found something.",'
                '"continue_reason":"Inspect the result", "continue_at":"2026-12-01T12:00:00Z"}'
            )

    await main._run_free_turn_chain(
        marker=marker,
        service=_FakeSvc(),
        user_id="TestOwner",
        soul_id="TestSoul",
        conversation_id=conversation_id,
        session_id="session-123",
        initial_reason="research",
        initial_contract={
            "response_target": "listen",
            "response": "",
            "rehearsal": "starting",
        },
        safe_payload={"timezone": "UTC"},
        soul_card=None,
    )

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchall()
        activity_rows = con.execute("SELECT conversation_id, content FROM activity_messages").fetchall()
    finally:
        con.close()

    assert len(rows) == 1
    assert rows[0]["target"] == "private"
    assert rows[0]["target_conversation_id"] is None
    assert rows[0]["response_text"] == "I found something."
    assert [(row["conversation_id"], row["content"]) for row in activity_rows] == [
        ("activity:dm:Claude Code", "continued")
    ]
    assert calls == [True] and marker not in main._FREE_TURN_INFLIGHT
    assert len(scheduled) == (0 if annulment_error else 1)
    if annulment_error:
        assert any(record.exc_info and record.exc_info[0] is annulment_error
                   and "continuation chain failed" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_free_turn_chain_extracts_json_contract_after_prose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                "Good. Research is saved. I'll message him privately.\n\n"
                '{"working_thought":null,"annulments":[],"rehearsal":"continued",'
                '"response_target":"private","response":"Research is ready."}'
            )

        async def memorize(self, **_kwargs) -> dict[str, object]:
            return {"ok": True}

    try:
        with caplog.at_level(logging.WARNING):
            await main._run_free_turn_chain(
                marker="u1::Siri",
                service=_FakeSvc(),
                user_id="u1",
                soul_id="Siri",
                conversation_id="whatsapp:dm:Marcos",
                session_id="session-123",
                initial_reason="research",
                initial_contract={
                    "response_target": "listen",
                    "response": "",
                    "rehearsal": "starting",
                },
                safe_payload={"timezone": "America/Lima"},
                soul_card=None,
            )
    finally:
        main._FREE_TURN_INFLIGHT.clear()

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchall()
    finally:
        con.close()

    assert len(rows) == 1
    assert rows[0]["target"] == "private"
    assert rows[0]["response_text"] == "Research is ready."
    assert any("extracted turn contract" in record.getMessage() for record in caplog.records)


def test_free_turn_follow_up_payload_excludes_caller_timezone_and_runtime_overrides() -> None:
    payload = main._free_turn_followup_payload(
        {
            "user": {"user_id": "TestOwner", "soul_id": "TestSoul"},
            "chat_name": "Test chat",
            "soul_card": "A response-only roleplay identity.",
            "claude_code": False,
            "llm_profiles": {"default": {"api_key": "test-key", "chat_model": "test-model"}},
            "time_zone": "America/Lima",
            "time_zone_offset_min": -300,
        }
    )

    assert payload["chat_name"] == "Test chat"
    assert "soul_card" not in payload
    assert "claude_code" not in payload
    assert "llm_profiles" not in payload
    assert "time_zone" not in payload
    assert "time_zone_offset_min" not in payload


@pytest.mark.parametrize("value, expected", [
    ("2026-06-15T14:00:00", "2026-06-15T19:00:00+00:00"),
    ("2026-06-15T14:00:00+02:00", "2026-06-15T12:00:00+00:00"),
    ("2026-06-15T14:00:00Z", "2026-06-15T14:00:00+00:00"),
    ("Monday, June 15, 2026 14:00 PET", "2026-06-15T19:00:00+00:00"),
    ("not a date at all", None), ("", None), (None, None),
])
def test_parse_free_turn_follow_up_at_uses_server_timezone_for_naive_dates(monkeypatch, value, expected):
    from zoneinfo import ZoneInfo
    monkeypatch.setattr(main._memorize_endpoint, "server_timezone", lambda: ZoneInfo("America/Lima"))
    result = main._parse_free_turn_follow_up_at(value)
    assert (result.isoformat() if result is not None else None) == expected


def test_free_turn_follow_up_schedule_persists_pending_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)

    followup_id = main._schedule_free_turn_follow_up(
        user_id="u1",
        soul_id="TestSoul",
        conversation_id="whatsapp:group:fictional@g.us:fictional@lid",
        continue_at=(datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        continue_reason="Check whether the fictional owner got home safely.",
        safe_payload={"user": {"user_id": "u1", "soul_id": "TestSoul"}},
    )

    assert followup_id
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM free_turn_followups WHERE id = ?", (followup_id,)).fetchone()
    finally:
        con.close()
    assert row is not None
    assert row["status"] == "pending"
    assert row["conversation_id"] == "whatsapp:group:fictional@g.us"
    payload = json.loads(row["payload_json"])
    assert "user" not in payload
    assert payload["follow_up_reason"] == "Check whether the fictional owner got home safely."


@pytest.mark.parametrize("error", [OSError("Fictional source missing"), ValueError("Fictional bad source"),
    RuntimeError("Fictional invariant failure"), TypeError("Fictional bug"),
    sqlite3.ProgrammingError("Fictional binding bug"), sqlite3.InterfaceError("Fictional interface bug")])
def test_automatic_source_failure_events_do_not_mask_programming_errors(monkeypatch, error):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:source-error-kind"
    initial, _ = main._write_conversation_state(cid, **scope, updates={})
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    monkeypatch.setattr(main, "_MIN_CHUNK_TOKENS", 1)
    monkeypatch.setattr(main, "_unmemorized_sleep_gap_detected", lambda *_a, **_kw: True)
    def broken(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(main, "_build_cross_conversation_payload", broken)
    history = [{"role": "user", "content": "Fictional saved source", "source_conversation_index": 0}]
    def prepare():
        return main._prepare_auto_memorize(cid, *scope.values(), {}, initial, history, dry_run=False)
    if isinstance(error, (OSError, ValueError)):
        assert prepare()[1] is None
        first = main._paid_work_state(**scope)["memorize_failure"]
        assert prepare()[1] is None
        second = main._paid_work_state(**scope)["memorize_failure"]
        assert first["failure_id"] != second["failure_id"]
        assert {key: value for key, value in first.items() if key != "failure_id"} == {
            key: value for key, value in second.items() if key != "failure_id"}
        assert second["paused"] and str(error) in second["error"]
    else:
        with pytest.raises(type(error)) as raised:
            prepare()
        assert raised.value is error and main._paid_work_state(**scope)["memorize_failure"] is None


def test_cross_memorize_refuses_lost_published_mentra_history(tmp_path, monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = conversation_sources.MENTRA_CONVERSATION_ID
    db_path = tmp_path / "TestSoul.db"
    storage = tmp_path / "mentra"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_args: db_path)
    monkeypatch.setattr(main, "_resolve_cross_source_paths", lambda: (tmp_path, None, None, None))
    monkeypatch.setattr(conversation_sources, "mentra_storage_dir", lambda: storage)
    # Working thoughts may register this chat before its first transcript.
    main._write_conversation_state(cid, **scope, updates={"memorize_chat": True})
    with main._sqlite_connect(db_path) as con:
        con.row_factory = sqlite3.Row
        assert main._cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True) == {}
        conversation_sources.persist_mentra_history_snapshot(
            storage_dir=storage, **scope, conversation_id=cid, history=[{
                "sequence": 1, "role": "user", "content": "A fictional saved line.",
                "received_at": "2026-10-12T12:00:00Z",
            }],
        )
        tail = main._cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True)
        assert tail[cid][0]["content"] == "A fictional saved line."
        path = next((storage / "transcripts").rglob("latest_history.json"))
        path.unlink()
        with pytest.raises(HTTPException) as refused:
            main._cross_history._load_cross_memorize_tails_from_sources(con, **scope, strict=True)
        assert refused.value.status_code == 409
        assert "restore it before retrying" in refused.value.detail
        assert not path.exists()


def test_free_turn_discovery_uses_injected_paths_and_canonical_soul_exclusions(tmp_path, monkeypatch):
    base_path = tmp_path / "base.db"
    procedural_path = tmp_path / "procedural.db"
    soul_path = tmp_path / "Test Soul.db"
    for path in (base_path, procedural_path, soul_path):
        path.touch()
    (tmp_path / "directory.db").mkdir()
    (tmp_path / "ignored.bak").touch()
    try:
        (tmp_path / "alias.db").symlink_to(soul_path)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    config = {"storage": {"sqlite_dir": str(tmp_path / "unused")},
              "procedural": {"db_path": str(procedural_path)}}
    base_dsn = f"sqlite:///{base_path}"
    monkeypatch.setattr(main, "_CONFIG", config)
    monkeypatch.setattr(main, "_STORAGE_STATUS", {"dsn": base_dsn})
    calls = []

    def injected_directory(cfg, *, fallback_dsn):
        calls.append((cfg, fallback_dsn))
        return tmp_path

    monkeypatch.setattr(main, "_sqlite_dir_from_cfg", injected_directory)
    assert main._free_turn_followup_db_paths() == [soul_path]
    assert calls == [(config, base_dsn)]
    assert config["storage"]["sqlite_dir"] == str(tmp_path / "unused")


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["before_publish", "after_publish", "during_mark", "legacy_published"])
async def test_scheduled_wake_restart_respects_atomic_publication(monkeypatch, interruption):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    path = main._sqlite_current_path(**scope)
    monkeypatch.setattr(main._owner, "read_owner", lambda _config: scope["user_id"])
    monkeypatch.setattr(main, "_free_turn_followup_db_paths", lambda: [path])
    monkeypatch.setattr(main, "_FREE_TURN_FOLLOW_UP_TASK", None)
    main._write_conversation_state("chat:restart-wake", **scope, updates={})
    with main._sqlite_connect(path) as con:
        main._ensure_whatsapp_outbounds_schema(con)
    followup_id = main._schedule_free_turn_follow_up(
        **scope, conversation_id="chat:restart-wake", continue_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        continue_reason="Fictional reminder", safe_payload={},
    )
    async def retrieve(*_args, **_kwargs):
        return {"turn_user_prompt": "Fictional prompt", "turn_system_prompt": "Fictional system"}
    attempts = []
    async def turn(*_args, **_kwargs):
        attempts.append(1)
        if len(attempts) == 1 and interruption == "before_publish":
            raise asyncio.CancelledError()
        result = {"response_target": "private", "response": "Fictional wake"}
        main._TURN_REPLY_PUBLISHER.get()(result)
        if len(attempts) == 1 and interruption == "after_publish":
            raise asyncio.CancelledError()
        return result
    original_mark = main._mark_free_turn_followup
    def mark(*args, **kwargs):
        original_mark(*args, **kwargs)
        if interruption == "during_mark" and kwargs["status"] == "completed":
            raise RuntimeError("Fictional publication write failure")
    monkeypatch.setattr(main, "conversation_retrieve", retrieve)
    monkeypatch.setattr(main, "conversation_turn", turn)
    monkeypatch.setattr(main, "_mark_free_turn_followup", mark)
    claimed = main._claim_due_free_turn_followups(path, now=datetime.now(UTC))
    if interruption == "legacy_published":
        main._insert_whatsapp_outbound(
            **scope, origin_conversation_id="chat:restart-wake", target="private", response_text="Fictional old wake",
            metadata={"followup_id": followup_id},
        )
    elif interruption == "during_mark":
        await main._run_free_turn_followup(claimed[0], path)
    else:
        with pytest.raises(asyncio.CancelledError):
            await main._run_free_turn_followup(claimed[0], path)
    async def idle_scheduler():
        await asyncio.Event().wait()
    monkeypatch.setattr(main, "_free_turn_followup_scheduler", idle_scheduler)
    async with main._app_lifespan(main.app):
        with main._sqlite_connect(path) as con:
            status = con.execute("SELECT status FROM free_turn_followups WHERE id=?", (followup_id,)).fetchone()[0]
        assert status == {"before_publish": "pending", "after_publish": "completed", "during_mark": "failed",
                          "legacy_published": "completed"}[interruption]
    assert await main._run_due_free_turn_followups_once() == int(interruption == "before_publish")
    with main._sqlite_connect(path) as con:
        assert con.execute("SELECT COUNT(*) FROM whatsapp_pending_outbounds").fetchone()[0] == int(interruption != "during_mark")
    assert len(attempts) == {"before_publish": 2, "after_publish": 1, "during_mark": 1, "legacy_published": 0}[interruption]


@pytest.mark.asyncio
async def test_scheduler_claims_only_the_wake_it_starts():
    pending, started = ["first", "second"], []
    def claim(_path, *, now, limit):
        assert limit == 1
        assert len(started) == 2 - len(pending)
        return [{"id": pending.pop(0)}] if pending else []
    async def run(row, _path):
        started.append(row["id"])
    assert await main._free_turn._run_due_free_turn_followups_once(
        free_turn_followup_db_paths=lambda: [Path("fictional.db")],
        claim_due_free_turn_followups=claim, run_free_turn_followup=run,
    ) == 2
    assert started == ["first", "second"]


@pytest.mark.asyncio
async def test_undo_atomically_removes_only_matching_pending_wakes(monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid, turn_id = "chat:undo-wake", "fictional-turn"
    main._write_conversation_state(cid, **scope, updates={
        "memory_cache": ["before", "turn"],
        "undo_snapshot": {"turn_id": turn_id, "memory_cache_entry": "turn"},
    })
    wakes = []
    for chat, origin, status in [(cid, turn_id, "pending"), (cid, "other-turn", "pending"),
                                  ("chat:other", turn_id, "pending"), (cid, turn_id, "running")]:
        wake = main._schedule_free_turn_follow_up(
            **scope, conversation_id=chat, continue_at=(datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
            continue_reason="Fictional reminder", safe_payload={}, turn_id=origin,
        )
        wakes.append(wake)
        with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
            con.execute("UPDATE free_turn_followups SET status=? WHERE id=?", (status, wake))
    with monkeypatch.context() as failure:
        def reject(_con):
            raise RuntimeError("Fictional wake cancellation failure")
        failure.setattr(main, "_ensure_free_turn_followups_schema", reject)
        with pytest.raises(RuntimeError, match="wake cancellation"):
            await main.conversation_turn_undo(cid, {"user": scope, "turn_id": turn_id})
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["undo_snapshot"]["turn_id"] == turn_id
    assert (await main.conversation_turn_undo(cid, {"user": scope, "turn_id": "wrong-turn"}))["status"] == "snapshot_mismatch"
    assert (await main.conversation_turn_undo(cid, {"user": scope, "turn_id": turn_id}))["status"] == "restored"
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        remaining = {row[0] for row in con.execute("SELECT id FROM free_turn_followups")}
    assert remaining == set(wakes[1:])
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["memory_cache"] == ["before"]


@pytest.mark.parametrize("timeout", [7200, 60])
def test_free_turn_claim_reclaims_without_new_followup(tmp_path, monkeypatch, timeout):
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _uid, _sid: db_path)
    now = datetime(2026, 10, 12, 12, tzinfo=UTC)
    followup_id = main._schedule_free_turn_follow_up(
        user_id="TestOwner", soul_id="TestSoul", conversation_id="sillytavern:test-chat",
        continue_at=(now + timedelta(seconds=10)).isoformat(), continue_reason="Check the task.",
        safe_payload={"user": {"user_id": "TestOwner", "soul_id": "TestSoul"}},
    )
    assert main._claim_due_free_turn_followups(db_path, now=now, claim_timeout_seconds=timeout) == []
    now += timedelta(seconds=10)
    claimed = main._claim_due_free_turn_followups(db_path, now=now, claim_timeout_seconds=timeout)
    assert [row["id"] for row in claimed] == [followup_id]
    assert claimed[0]["status"] == "running"
    for elapsed in (1, timeout):
        assert main._claim_due_free_turn_followups(
            db_path, now=now + timedelta(seconds=elapsed), claim_timeout_seconds=timeout,
        ) == []
    reclaimed = main._claim_due_free_turn_followups(
        db_path, now=now + timedelta(seconds=timeout + 1), claim_timeout_seconds=timeout,
    )
    assert [row["id"] for row in reclaimed] == [followup_id]
    assert reclaimed[0]["user_id"] == "TestOwner"
    assert reclaimed[0]["soul_id"] == "TestSoul"
    assert reclaimed[0]["payload"] == claimed[0]["payload"]


def test_free_turn_claim_does_not_recreate_database_deleted_after_precheck(tmp_path, monkeypatch):
    db_path = tmp_path / "TestSoul.db"
    db_path.touch()

    def deleted_after_check(*_args, **_kwargs):
        db_path.unlink()
        return True

    monkeypatch.setattr(main, "_sqlite_has_rows_quietly", deleted_after_check)
    with pytest.raises(sqlite3.OperationalError):
        main._claim_due_free_turn_followups(db_path, now=datetime.now(UTC))
    assert not db_path.exists()


def test_free_turn_empty_claim_does_not_create_wal_sidecars(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "TestSoul.db"
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("PRAGMA journal_mode=WAL")
        main._ensure_free_turn_followups_schema(con)
    finally:
        con.close()
    for suffix in ("-wal", "-shm"):
        (tmp_path / f"TestSoul.db{suffix}").unlink(missing_ok=True)

    checked_tables = []
    has_rows = main._sqlite_has_rows_quietly

    def checked(*args, **kwargs):
        checked_tables.append(kwargs["table"])
        return has_rows(*args, **kwargs)

    monkeypatch.setattr(main, "_sqlite_has_rows_quietly", checked)

    claimed = main._claim_due_free_turn_followups(db_path, now=datetime.now(UTC))

    assert claimed == []
    assert checked_tables == ["free_turn_followups"]
    assert not (tmp_path / "TestSoul.db-wal").exists()
    assert not (tmp_path / "TestSoul.db-shm").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown_phase", [None, "retrieve", "turn"])
async def test_due_free_turn_follow_up_runs_fresh_turn_and_queues_outbound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shutdown_phase: str | None,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_SHUTDOWN_STATE", {**main._SHUTDOWN_STATE, "draining": False, "stopping": False})
    monkeypatch.setattr(main, "_ACTIVE_WORK_REQUESTS", 0)
    monkeypatch.setattr(main, "_BACKGROUND_TASKS", set())
    monkeypatch.setattr(main, "_FREE_TURN_FOLLOW_UP_INFLIGHT", set())
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)
    monkeypatch.setattr(main, "_free_turn_followup_db_paths", lambda: [db_path])
    monkeypatch.setattr(main._owner, "read_owner", lambda _config: "u1")

    followup_id = main._schedule_free_turn_follow_up(
        user_id="u1",
        soul_id="TestSoul",
        conversation_id="whatsapp:dm:test-owner",
        continue_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        continue_reason="Check whether the owner got home safely.",
        safe_payload={
            "user": {"user_id": "u1", "soul_id": "TestSoul"},
            "chat_name": "Test Owner",
            "allow_public_response": True,
        },
    )
    assert followup_id
    calls: dict[str, Any] = {}
    entered, release = asyncio.Event(), asyncio.Event()

    async def _fake_retrieve(conversation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls["retrieve"] = {"conversation_id": conversation_id, "payload": payload}
        if shutdown_phase == "retrieve":
            entered.set()
            await release.wait()
        return {
            "ok": True,
            "turn_user_prompt": "fresh prompt",
            "turn_system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "result": {"categories": [], "items": [], "resources": []},
            "turn_prompt_source": "conversation_retrieve",
            "turn_history": [{"role": "user", "content": "fresh history"}],
        }

    async def _fake_turn(conversation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls["turn"] = {"conversation_id": conversation_id, "payload": payload}
        calls["preserve_undo"] = main._TURN_PRESERVE_UNDO.get()
        if shutdown_phase == "turn":
            entered.set()
            await release.wait()
        result = {"ok": True, "response_target": "private", "response": "follow-up note"}
        main._TURN_REPLY_PUBLISHER.get()(result)
        return result

    monkeypatch.setattr(main, "conversation_retrieve", _fake_retrieve)
    monkeypatch.setattr(main, "conversation_turn", _fake_turn)

    if shutdown_phase is None:
        assert await main._run_due_free_turn_followups_once() == 1
    else:
        signals: list[int] = []
        monkeypatch.setattr(main.signal, "raise_signal", signals.append)
        followup_task = asyncio.create_task(main._run_due_free_turn_followups_once())
        shutdown_task = None
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert main._FREE_TURN_FOLLOW_UP_INFLIGHT
            assert main._begin_shutdown_drain("test", "fixture shutdown", 0)
            shutdown_task = asyncio.create_task(main._shutdown_when_idle(max_wait_sec=0))
            await asyncio.sleep(0.1)
            assert signals == []
            release.set()
            assert await asyncio.wait_for(followup_task, timeout=1) == 1
            await asyncio.wait_for(shutdown_task, timeout=1)
            assert signals == [main.signal.SIGINT]
            assert not main._FREE_TURN_FOLLOW_UP_INFLIGHT
            monkeypatch.setattr(main, "_claim_due_free_turn_followups",
                                lambda *_a, **_k: pytest.fail("No new claims during drain"))
            assert await main._run_due_free_turn_followups_once() == 0
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(followup_task, *([shutdown_task] if shutdown_task else []),
                                                 return_exceptions=True), timeout=2)
    assert calls["preserve_undo"] is True
    assert main._TURN_PRESERVE_UNDO.get() is False
    assert main._TURN_REPLY_PUBLISHER.get() is None

    assert calls["retrieve"]["payload"]["load_source_history"] is True
    assert calls["retrieve"]["payload"]["is_live_turn"] is False
    assert "message" not in calls["retrieve"]["payload"]
    assert "query" not in calls["retrieve"]["payload"]
    assert calls["retrieve"]["payload"]["self_turn_label"] == "Scheduled wake"
    assert "Check whether the owner got home safely." in calls["retrieve"]["payload"]["self_turn_directive"]
    assert "message" not in calls["turn"]["payload"]
    assert calls["turn"]["payload"]["load_source_history"] is True
    assert calls["turn"]["payload"]["history"] == []
    assert calls["turn"]["payload"]["self_turn_label"] == "Scheduled wake"
    assert "Check whether the owner got home safely." in calls["turn"]["payload"]["self_turn_directive"]
    assert calls["turn"]["payload"]["prompt_override_payload"]["user_prompt"] == "fresh prompt"
    trace_id = calls["retrieve"]["payload"]["trace_id"]
    assert isinstance(trace_id, str)
    assert len(trace_id) == 32
    assert calls["turn"]["payload"]["trace_id"] == trace_id

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        followup = con.execute("SELECT * FROM free_turn_followups WHERE id = ?", (followup_id,)).fetchone()
        outbounds = con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchall()
    finally:
        con.close()

    assert followup["status"] == "completed"
    assert len(outbounds) == 1
    assert outbounds[0]["target"] == "private"
    assert outbounds[0]["response_text"] == "follow-up note"
    metadata = json.loads(outbounds[0]["metadata_json"])
    assert metadata["followup_id"] == followup_id
    assert metadata["requested_target"] == "private"


@pytest.mark.asyncio
@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("failure", [None, "embedding", "state"])
async def test_due_free_turn_follow_up_from_sillytavern_queues_private_whatsapp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: bool,
    failure,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)
    monkeypatch.setattr(main, "_free_turn_followup_db_paths", lambda: [db_path])
    monkeypatch.setattr(main._owner, "read_owner", lambda _config: "TestOwner")

    followup_id = main._schedule_free_turn_follow_up(
        user_id="TestOwner",
        soul_id="TestSoul",
        conversation_id="sillytavern:chat-1",
        continue_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        continue_reason="Report the fictional garden findings.",
        safe_payload={"user": {"user_id": "TestOwner", "soul_id": "TestSoul"}},
    )
    assert followup_id
    with main._sqlite_connect(db_path) as con:
        stored = json.loads(con.execute("SELECT payload_json FROM free_turn_followups WHERE id = ?", (followup_id,)).fetchone()[0])
        stored["soul_card"] = "An old queued roleplay identity."
        con.execute("UPDATE free_turn_followups SET payload_json = ? WHERE id = ?", (json.dumps(stored), followup_id))
    calls = []
    operations = []
    original_rows = []
    native_runner = main._run_free_turn_followup
    native_turn = main.conversation_turn

    class Service(AnchorService):
        _claude_code = cli

        async def chat(self, _prompt, **kwargs):
            assert bool(kwargs.get("session_id")) is cli
            return json.dumps({"working_thought": None, "annulments": [], "rehearsal": "Fictional findings.",
                              "response_target": "respond", "response": "I found it.",
                              "activity_recap": "I checked the fictional garden.",
                              **({"continue_reason": "Inspect again", "continue_at": "2026-12-01T12:00:00Z"}
                                 if failure else {})})

    def service(payload, *, operation=None):
        operations.append(operation)
        assert operation == "other_reply"
        return Service()

    monkeypatch.setattr(main, "_get_service_from_payload", service)
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_kw: {})
    monkeypatch.setattr(main, "_prepare_auto_memorize", lambda *_a, **_kw: (0, None))
    monkeypatch.setitem(main._CONFIG, "claude_code", cli)
    monkeypatch.setitem(main._CONFIG, "retrieve", {"apimw_enabled": False})
    if failure:
        def fail_state(*_args, **_kwargs):
            raise sqlite3.OperationalError("Fictional state write failure")

        async def fail_embedding(**_kwargs):
            raise TimeoutError("Fictional intention embedding failure")

        if failure == "embedding":
            monkeypatch.setattr(main, "_prepare_annulment_memories", fail_embedding)
        else:
            monkeypatch.setattr(main, "_turn_state_write", fail_state)

    async def capture_runner(row, path):
        original_rows.append(row)
        await native_runner(row, path)

    async def _fake_retrieve(_conversation_id: str, _payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(_payload)
        return {
            "ok": True,
            "turn_user_prompt": "fresh prompt",
            "turn_system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "result": {"categories": [], "items": [], "resources": []},
            "turn_prompt_source": "conversation_retrieve",
        }

    async def _fake_turn(_conversation_id: str, _payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(_payload)
        return await native_turn(_conversation_id, _payload)

    monkeypatch.setattr(main, "conversation_retrieve", _fake_retrieve)
    monkeypatch.setattr(main, "conversation_turn", _fake_turn)
    monkeypatch.setattr(main, "_run_free_turn_followup", capture_runner)

    assert await main._run_due_free_turn_followups_once() == 1
    assert len(calls) == 2
    for payload in calls:
        assert "soul_card" not in payload
        assert payload["follow_up_reason"] == stored["follow_up_reason"]
        assert stored["follow_up_reason"] in payload["self_turn_directive"]
        assert payload["user"] == {"user_id": "TestOwner", "soul_id": "TestSoul", "conversation_id": "sillytavern:chat-1"}
    assert original_rows[0]["payload"] == stored
    assert operations == ["other_reply"]

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        followup = con.execute("SELECT * FROM free_turn_followups WHERE id = ?", (followup_id,)).fetchone()
        assert con.execute("SELECT COUNT(*) FROM free_turn_followups").fetchone()[0] == 1
        outbounds = con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchall()
    finally:
        con.close()

    assert followup["status"] == "completed"
    if failure:
        assert "504" in followup["last_error"] if failure == "embedding" else "500" in followup["last_error"]
    assert json.loads(followup["payload_json"]) == stored
    assert len(outbounds) == 1
    assert outbounds[0]["origin_conversation_id"] == "sillytavern:chat-1"
    assert outbounds[0]["target"] == "private"
    metadata = json.loads(outbounds[0]["metadata_json"])
    assert metadata["requested_target"] == "respond"
    assert main._TURN_REPLY_PUBLISHER.get() is None and main._TURN_PRESERVE_UNDO.get() is False
    if failure:
        # A call outside the scheduled wrapper must still fail without publishing.
        with pytest.raises(HTTPException):
            await native_turn("sillytavern:chat-1", calls[-1])
        with main._sqlite_connect(db_path) as con:
            assert con.execute("SELECT COUNT(*) FROM whatsapp_pending_outbounds").fetchone()[0] == 1


@pytest.mark.asyncio
async def test_due_free_turn_follow_up_enqueue_failure_marks_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _user_id, _soul_id: db_path)
    monkeypatch.setattr(main, "_free_turn_followup_db_paths", lambda: [db_path])
    monkeypatch.setattr(main._owner, "read_owner", lambda _config: "u1")

    followup_id = main._schedule_free_turn_follow_up(
        user_id="u1",
        soul_id="TestSoul",
        conversation_id="whatsapp:dm:test-owner",
        continue_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        continue_reason="Check in.",
        safe_payload={"user": {"user_id": "u1", "soul_id": "TestSoul"}},
    )
    assert followup_id

    async def _fake_retrieve(_conversation_id: str, _payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "turn_user_prompt": "fresh prompt",
            "turn_system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "result": {"categories": [], "items": [], "resources": []},
            "turn_prompt_source": "conversation_retrieve",
        }

    async def _fake_turn(_conversation_id: str, _payload: dict[str, Any]) -> dict[str, Any]:
        result = {"ok": True, "response_target": "private", "response": "Checking in."}
        main._TURN_REPLY_PUBLISHER.get()(result)
        return result

    def _fail_insert(**_kwargs: Any) -> str:
        raise RuntimeError("queue unavailable")

    monkeypatch.setattr(main, "conversation_retrieve", _fake_retrieve)
    monkeypatch.setattr(main, "conversation_turn", _fake_turn)
    monkeypatch.setattr(main, "_insert_whatsapp_outbound", _fail_insert)

    assert await main._run_due_free_turn_followups_once() == 1

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        followup = con.execute("SELECT * FROM free_turn_followups WHERE id = ?", (followup_id,)).fetchone()
    finally:
        con.close()

    assert followup["status"] == "failed"
    assert "RuntimeError: queue unavailable" in followup["last_error"]


@pytest.mark.asyncio
async def test_conversation_turn_allows_respond_when_chat_name_missing_and_logs_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "Echo.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return (
                '{"working_thought":null,"annulments":[],"rehearsal":"replying",'
                '"response_target":"respond","response":"hi Bob"}'
            )

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)

    payload = {
        "user": {"user_id": "u1", "soul_id": "Echo", "conversation_id": "cid-turn"},
        "message": "hey",
        "user_name": "Bob",
        "history": [],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    caplog.set_level(logging.WARNING)
    out = await main.conversation_turn("cid-turn", payload)

    assert out["ok"] is True
    assert out["response"] == "hi Bob"
    assert "missing chat_name for respond" in caplog.text


def test_clear_background_error_if_apimw_owned_preserves_non_apimw_error(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[dict[str, object]] = []
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"last_background_error": "forced_memorize: RuntimeError: LLM refused"},
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda conversation_id, soul_id, user_id, updates: writes.append(dict(updates)) or ({"ok": True}, Path("/tmp/fake.db")),
    )
    main._clear_background_error_if_apimw_owned("cid", soul_id="Echo", user_id="u1")
    assert writes == []


def test_clear_background_error_if_apimw_owned_clears_apimw_error(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[dict[str, object]] = []
    monkeypatch.setattr(
        main,
        "_load_turn_state_and_soul_card",
        lambda *_a, **_k: (
            {"last_background_error": "apimw_failed: RuntimeError: boom"},
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        main,
        "_write_conversation_state",
        lambda conversation_id, soul_id, user_id, updates: writes.append(dict(updates)) or ({"ok": True}, Path("/tmp/fake.db")),
    )
    main._clear_background_error_if_apimw_owned("cid", soul_id="Echo", user_id="u1")
    assert len(writes) == 1
    assert writes[0]["last_background_error"] is None
    assert writes[0]["last_background_error_at"] is None


# --- whatsapp outbound media_path ---

@pytest.mark.asyncio
async def test_whatsapp_outbound_insert_claim_row_with_media_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "TestSoul.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _u, _s: db_path)
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA user_version=1")

    out_id = main._insert_whatsapp_outbound(
        user_id="u1",
        soul_id="TestSoul",
        origin_conversation_id="whatsapp:group:fictional-group@g.us:fictional-sender@lid",
        target="private",
        response_text="",
        media_path=str(tmp_path / "report.pdf"),
        metadata={"source": "test"},
    )
    assert out_id.startswith("waout_")

    claimed = await main.whatsapp_outbounds_claim(
        {"user_id": "u1", "soul_id": "TestSoul", "claimed_by": "hermes-test", "limit": 10}
    )
    rows = claimed["outbounds"]
    assert len(rows) == 1
    assert rows[0]["id"] == out_id
    assert rows[0]["origin_conversation_id"] == "whatsapp:group:fictional-group@g.us"
    assert rows[0]["media_path"] == str(tmp_path / "report.pdf")
    assert rows[0]["response_text"] == ""


def test_companion_memory_uses_canonical_whatsapp_group_conversation_id() -> None:
    captured: dict[str, Any] = {}

    def _create_item(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(id="mem_1")

    out = segment.create_companion_memory(
        SimpleNamespace(database=SimpleNamespace(memory_item_repo=SimpleNamespace(create_item=_create_item))),
        user_id="Marcos",
        soul_id="Siri",
        conversation_id="whatsapp:group:18322935409-1579788049@g.us:222685531500721@lid",
        summary="I noticed the pattern.",
        embedding=[0.1],
        happened_at=None,
    )

    assert out == "mem_1"
    assert captured["conversation_id"] == "whatsapp:group:18322935409-1579788049@g.us"
    assert captured["user_data"]["conversation_id"] == "whatsapp:group:18322935409-1579788049@g.us"


@pytest.mark.asyncio
async def test_whatsapp_outbound_text_or_media_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "SiriTest.db"
    monkeypatch.setattr(main, "_sqlite_current_path", lambda _u, _s: db_path)

    with pytest.raises(ValueError, match="response_text or media_path is required"):
        main._insert_whatsapp_outbound(
            user_id="u1",
            soul_id="Siri",
            origin_conversation_id="whatsapp:dm:Marcos",
            target="respond",
            response_text="",
            media_path=None,
        )


def test_whatsapp_outbounds_schema_reopen_preserves_current_rows(tmp_path: Path) -> None:
    import sqlite3 as _sqlite3
    db_path = tmp_path / "existing.db"
    con = _sqlite3.connect(str(db_path))
    con.row_factory = _sqlite3.Row
    main._ensure_whatsapp_outbounds_schema(con)
    con.execute("""INSERT INTO whatsapp_pending_outbounds
        (id, user_id, soul_id, origin_conversation_id, target, response_text, created_at, updated_at, media_path)
        VALUES ('outbound', 'TestOwner', 'TestSoul', 'chat:fixture', 'private', 'fictional image', 'now', 'now', 'image.png')""")
    before = tuple(con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchone())
    main._ensure_whatsapp_outbounds_schema(con)
    assert tuple(con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchone()) == before
    cols = {row[1] for row in con.execute("PRAGMA table_info(whatsapp_pending_outbounds)")}
    assert "media_path" in cols
    con.close()


# --- normal-turn attachment delivery ---

def _make_turn_monkeypatches(
    monkeypatch: pytest.MonkeyPatch,
    db_path: "Path",
    chat_response: str,
) -> None:
    """Shared setup for conversation_turn attachment tests."""

    class _FakeSvc(AnchorService):
        async def chat(self, *_args, **_kwargs) -> str:
            return chat_response

    def _fake_persist_annulment_memories(**_kwargs):
        return []

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_k: _FakeSvc())
    monkeypatch.setattr(main, "_load_soul_gen_config", lambda *_a, **_k: {})
    monkeypatch.setattr(
        main,
        "_turn_state_read",
        lambda *_a, **_k: (
            {"digest_cursor": 0},
            None,
            db_path,
            [],
            [],
            0,
            None,
        ),
    )
    monkeypatch.setattr(main, "_turn_state_write", lambda *_a, **_k: ({"digest_cursor": 0, "undo_snapshot": {"turn_id": "fixture-turn"}}, db_path, []))
    monkeypatch.setattr(main, "_persist_annulment_memories", _fake_persist_annulment_memories)
    monkeypatch.setattr(main, "_record_call", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_current_whatsapp_active_since_for_soul", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_sqlite_current_path", lambda *_a, **_k: db_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("target", ["respond", "private"])
async def test_conversation_turn_attachment_enqueues_captioned_outbound_without_inline_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scheduled: bool,
    target: str,
) -> None:
    """Ordinary and scheduled WhatsApp turns each queue media exactly once."""
    caption = "Here is your report."
    db_path = tmp_path / "TestSoul.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    workspace = tmp_path / "fictional-workspace"
    workspace.mkdir()
    media_path = workspace / "report.pdf"
    media_path.write_text("report")
    media = str(media_path)
    monkeypatch.setitem(main._CONFIG, "claude_code_workspace", str(workspace))
    _make_turn_monkeypatches(
        monkeypatch,
        db_path,
        '{"working_thought":null,"annulments":[],"rehearsal":"done",'
        f'"response_target":"{target}","response":"{caption}",'
        f'"attachment":"{media}"}}',
    )

    payload = {
        "user": {"user_id": "u1", "soul_id": "TestSoul", "conversation_id": "whatsapp:dm:test-owner"},
        "message": "send me the report",
        "user_name": "Test Owner",
        "chat_name": "Test Owner",
        "chat_type": "dm",
        "history": [],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    if scheduled:
        def publish(contract):
            main._free_turn._queue_free_turn_reply(
                contract, user_id="u1", soul_id="TestSoul", conversation_id="whatsapp:dm:test-owner",
                metadata={"source": "free_turn_follow_up"}, insert_whatsapp_outbound=main._insert_whatsapp_outbound,
            )

        out = await main._scheduled_conversation_turn("whatsapp:dm:test-owner", payload, publish_reply=publish)
    else:
        out = await main.conversation_turn("whatsapp:dm:test-owner", payload)

    assert out["ok"] is True
    assert out["response"] == (caption if scheduled else "")
    if scheduled:
        assert "queued_response" not in out
    else:
        assert out["queued_response"] == caption
    assert "attachment" not in out

    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM whatsapp_pending_outbounds").fetchall()
    finally:
        con.close()

    assert len(rows) == 1
    assert rows[0]["response_text"] == caption
    assert rows[0]["media_path"] == media
    assert rows[0]["target"] == target
    import json as _json
    meta = _json.loads(rows[0]["metadata_json"] or "{}")
    assert meta.get("source") == ("free_turn_follow_up" if scheduled else "turn_attachment")


@pytest.mark.asyncio
async def test_conversation_turn_listen_target_attachment_does_not_enqueue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Attachment on a listen-target turn is logged as an error but not enqueued."""
    db_path = tmp_path / "SiriTest.db"
    con = main._sqlite_connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        main._sqlite_ensure_conversation_state_schema(con)
        con.commit()
    finally:
        con.close()

    workspace = tmp_path / "siri-workspace"
    workspace.mkdir()
    media_path = workspace / "note.txt"
    media_path.write_text("note")
    media = str(media_path)
    monkeypatch.setitem(main._CONFIG, "claude_code_workspace", str(workspace))
    _make_turn_monkeypatches(
        monkeypatch,
        db_path,
        '{"working_thought":null,"annulments":[],"rehearsal":"watching",'
        f'"response_target":"listen","response":"",'
        f'"attachment":"{media}"}}',
    )

    payload = {
        "user": {"user_id": "u1", "soul_id": "Siri", "conversation_id": "whatsapp:dm:Marcos"},
        "message": "quiet",
        "user_name": "Marcos",
        "chat_name": "Marcos",
        "chat_type": "dm",
        "history": [],
        "prompt_override_payload": {
            "user_prompt": "prompt",
            "system_prompt": "system",
            "memory_cache": [],
            "intentions_active": [],
            "retrieve_rag": {"items": [], "categories": [], "resources": []},
        },
    }

    with caplog.at_level(logging.ERROR):
        out = await main.conversation_turn("whatsapp:dm:Marcos", payload)

    assert out["ok"] is True
    assert out["response"] == ""
    assert any("attachment dropped" in r.getMessage() for r in caplog.records)


def test_chunk_index_ranges_by_token_budget_splits_force_tail():
    # 75 words ≈ 100 tokens per message under estimate_tokens
    messages = [{"content": " ".join(["word"] * 75)} for _ in range(5)]
    ranges = main._memorize_endpoint._chunk_index_ranges_by_token_budget(
        messages, start_idx=0, end_idx=4, max_chunk_tokens=250
    )
    assert ranges == [(0, 1), (2, 3), (4, 4)]
    # no budget → single range; empty span → no ranges
    assert main._memorize_endpoint._chunk_index_ranges_by_token_budget(
        messages, start_idx=1, end_idx=4, max_chunk_tokens=0
    ) == [(1, 4)]
    assert main._memorize_endpoint._chunk_index_ranges_by_token_budget(
        messages, start_idx=3, end_idx=2, max_chunk_tokens=100
    ) == []
