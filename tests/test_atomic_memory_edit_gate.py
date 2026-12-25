import asyncio
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app import main


SCOPE = {"user_id": "TestOwner", "soul_id": "TestSoul"}


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_RECHECK", {})
    monkeypatch.setattr(main, "_CONSOLIDATION_RUNNING", {})
    monkeypatch.setattr(main, "_MEMORIZE_PROGRESS", {})
    monkeypatch.setattr(main, "_MEMORIZE_CANCEL", set())
    monkeypatch.setattr(main, "_soul_import_state", lambda *_args: (None, {}))
    monkeypatch.setattr(main, "_paid_work_state", lambda *_args: {})
    monkeypatch.setattr(main, "_defer_memorize_for_import", lambda *_args: False)
    monkeypatch.setattr(main, "_register_memorize_bounds", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(main._SHUTDOWN_STATE, "draining", False)
    return main._memorize_lock_key(**SCOPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("job", ["memorize", "import", "consolidation"])
async def test_running_memory_work_refuses_every_atomic_mutation(gate, monkeypatch, job):
    if job == "consolidation":
        main._CONSOLIDATION_RUNNING[tuple(SCOPE.values())] = False
    else:
        main._FORCED_MEMORIZE_INFLIGHT[gate] = job == "import"
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: pytest.fail("mutation reached service"))
    cases = [
        ("PATCH", "/memory/m1"), ("POST", "/memory/m1/approve"), ("DELETE", "/memory/m1"),
        ("DELETE", "/memory/m1/agent-removal"),
        ("PATCH", "/category/c1"), ("POST", "/category/c1/approve"),
        ("PUT", "/category/c1/memory/m1"), ("DELETE", "/category/c1/memory/m1"),
        ("PATCH", "/soul-summary/narrative_self"), ("POST", "/soul-summary/narrative_self/approve"),
        ("POST", "/integration/atomic/memories"), ("POST", "/integration/atomic/entities"),
        ("POST", "/integration/atomic/memories/from-chat"),
        ("POST", "/integration/atomic/memory-links"),
        ("PATCH", "/integration/atomic/entities/e1"), ("DELETE", "/integration/atomic/entities/e1"),
        ("POST", "/integration/atomic/entities/e1/merge"), ("POST", "/integration/atomic/entities/e1/ignore"),
        ("POST", "/integration/atomic/entities/e1/restore"),
        ("PUT", "/integration/atomic/memories/m1/entities/e1"),
        ("DELETE", "/integration/atomic/memories/m1/entities/e1"),
        ("POST", "/souls/TestSoul/relationships"), ("PATCH", "/souls/TestSoul/relationships/entity:e1"),
        ("DELETE", "/souls/TestSoul/relationships/entity:e1"),
        ("POST", "/souls/TestSoul/narrative_suggestion"),
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        for method, path in cases:
            params = {**SCOPE, "displayed_summary": "Original"}
            if (path.startswith("/integration/atomic/memories") and method == "POST") or (
                path.startswith("/souls/") and method != "DELETE"
            ):
                params = {"user_id": "OtherOwner", "soul_id": "OtherSoul"}
            body = {**SCOPE, "text": "A fictional memory"}
            if path.endswith("/from-chat"):
                body["memory_type"] = "knowledge"
            response = await client.request(method, path, params=params, json=body)
            assert response.status_code == 409, (method, path, response.text)
            assert "try again" in response.json()["detail"]
    assert (gate in main._FORCED_MEMORIZE_INFLIGHT) == (job != "consolidation")


@pytest.mark.asyncio
async def test_reads_workspace_and_other_soul_stay_available(gate, monkeypatch):
    main._FORCED_MEMORIZE_INFLIGHT[gate] = False
    calls = []
    svc = SimpleNamespace(
        graph_atomic_entities=lambda **_kw: {"entities": []},
        graph_create_entity=lambda *_a, **kw: calls.append(kw["where"]) or {"id": "e1"},
    )
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: svc)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        assert (await client.get("/integration/atomic/entities", params=SCOPE)).status_code == 200
        other = {**SCOPE, "soul_id": "OtherSoul"}
        assert (await client.post("/integration/atomic/entities", params=other,
                                  json={"name": "Fictional Garden", "entity_type": "place"})).status_code == 200
    assert calls == [other]
    assert main._FORCED_MEMORIZE_INFLIGHT == {gate: False}
    app = FastAPI()
    app.middleware("http")(main._trace_requests)
    app.add_api_route("/workspace/notes", lambda: {"saved": True}, methods=["POST"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/workspace/notes", params=SCOPE)).json() == {"saved": True}


@pytest.mark.asyncio
async def test_edit_claim_preserves_interrupted_memorize_retry_status(gate, monkeypatch):
    main._write_conversation_state("atomic:dm:TestSoul", **SCOPE, updates={"memorize_failure": {
        "conversation_id": "atomic:dm:TestSoul", "error": "Interrupted Memorize", "paused": False,
        "targets": {},
    }})
    main._FORCED_MEMORIZE_INFLIGHT[gate] = None
    monkeypatch.setattr(main, "_load_cross_memorize_tails_from_sources", lambda *_a, **_kw: {})
    status = await main.diag_memorize_pending(**SCOPE)
    assert status["paused"] and status["retry_operation"] == "memorize"


@pytest.mark.asyncio
async def test_malformed_manual_memory_body_keeps_validation(gate, monkeypatch):
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: pytest.fail("invalid body reached service"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.post("/integration/atomic/memories", content="{", headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert main._FORCED_MEMORIZE_INFLIGHT == {}


@pytest.mark.asyncio
async def test_chat_memory_creation_reread_and_review(gate, monkeypatch):
    svc = main.MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": main.STUserModel},
    )

    class Embedder:
        async def embed(self, texts):
            return [[0.4, 0.6] for _ in texts]

    monkeypatch.setattr(svc, "_select_embedding_client", lambda _: Embedder())
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _: svc)
    route = "/integration/atomic/memories"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        human = await client.post(route, json={**SCOPE, "text": "  Blue glass refracts light.\n"})
        chat = await client.post(f"{route}/from-chat", json={
            **SCOPE, "text": "  At Cloud Harbor we watched the paper regatta.\n",
            "memory_type": "episode", "source_role": "peer", "day": "2024-02-29",
        })
        assert (human.status_code, chat.status_code) == (200, 201), (human.text, chat.text)
        assert human.json()["approved_at"] is not None
        created = chat.json()
        assert created["approved_at"] is None
        assert created["memory_ref"] != human.json()["memory_ref"]
        reread = await client.get(f"/memory/memory-ref:M{created['memory_ref']}", params=SCOPE)
        assert reread.json() == created
        assert created["summary"] == "  At Cloud Harbor we watched the paper regatta.\n"
        assert created["memory_type"] == "episode"
        assert created["happened_at"].split("T")[0] == "2024-02-29"
        # A valid ISO day need not be representable as a local datetime on this platform.
        try:
            earliest_local = datetime.min.astimezone()
        except (ValueError, OverflowError, OSError):
            earliest_local = None
        earliest = await client.post(f"{route}/from-chat", json={
            **SCOPE, "text": "The regatta began.", "memory_type": "episode", "day": "0001-01-01",
        })
        pending_ids = {created["id"]}
        if earliest_local is None:
            assert earliest.status_code == 400
            assert earliest.json()["detail"] == "day cannot be represented in local time"
        else:
            assert earliest.status_code == 201
            assert earliest.json()["happened_at"] == earliest_local.isoformat()
            pending_ids.add(earliest.json()["id"])
        pending = await client.get("/pending", params=SCOPE)
        assert {row["id"] for row in pending.json()["items"]} == pending_ids
        assert all("previous_summary" not in row for row in pending.json()["items"])
        other = await client.get(f"/memory/{created['id']}", params={**SCOPE, "soul_id": "OtherSoul"})
        assert other.status_code == 404
    assert svc._get_database().memory_item_repo.list_items(SCOPE)[created["memory_id"]].source_role == "peer"


@pytest.mark.asyncio
async def test_correct_memory_source_without_replacing_evidence(gate, monkeypatch):
    svc = main.MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": main.STUserModel},
    )
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _: svc)
    monkeypatch.setattr(svc, "_select_embedding_client", lambda _: pytest.fail("metadata edit embedded text"))
    store = svc._get_database()
    item = store.memory_item_repo.create_item(
        memory_type="profile", summary="The harbor website lists the tides.", embedding=[0.1],
        user_data=SCOPE, source_role="user", speaker_id="user:testowner", speaker_label="TestOwner",
        source_message_ids=[7],
    )
    first, second = [store.entity_repo.create("Guide", "person", SCOPE) for _ in range(2)]
    foreign = store.entity_repo.create("Guide", "person", {**SCOPE, "soul_id": "Elsewhere"})
    url = f"/memory/memory:{item.id}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        async def edit(**fields):
            return await client.patch(url, params=SCOPE, json={"displayed_summary": item.summary, **fields})

        page = (await edit(memory_type="knowledge", source_role="environment")).raise_for_status().json()
        assert page["memory_type"] == "knowledge" and page["source_role"] == "environment"
        assert page["speaker_id"] is None and page["speaker_label"] is None
        named = (await edit(source_role="peer", source_entity_id=f"entity:{second.id}")).raise_for_status().json()
        assert named["speaker_id"] == f"entity:{second.id}" and named["speaker_label"] == "Guide"
        assert named["source_role"] == "peer" and not named["entity_ids"]
        saved = (await edit(day="2024-02-29")).raise_for_status().json()
        assert saved["speaker_id"] == named["speaker_id"]
        missing_role = await edit(source_entity_id=named["speaker_id"])
        assert missing_role.status_code == 400
        assert "requires a peer or entity role" in missing_role.json()["detail"]
        svc.graph_set_entity_ignored(first.id, ignored=True, where=SCOPE)
        for invalid in ({"source_role": "invalid"}, {"source_entity_id": named["speaker_id"]},
                        {"source_role": "soul", "source_entity_id": named["speaker_id"]},
                        *({"source_role": "entity", "source_entity_id": id_} for id_ in
                          ("Guide", "entity:gone", f"entity:{foreign.id}", f"entity:{first.id}"))):
            assert (await edit(memory_type="profile", **invalid)).is_error
        assert (await client.get(url, params=SCOPE)).json() == saved
        for role in ("soul", "user", "entity", None):
            result = (await edit(source_role=role)).raise_for_status().json()
            label = SCOPE.get(f"{role}_id")
            assert result["source_role"] == role and result["speaker_label"] == label
            assert result["speaker_id"] == (f"{role}:{label.lower()}" if label else None)
        assert result["memory_ref"] == item.memory_ref and result["approved_at"] is None
        assert store.memory_item_repo.get_item(item.id).source_message_ids == [7]


@pytest.mark.asyncio
async def test_memory_days_create_correct_clear_and_edit_together(gate, monkeypatch):
    svc = main.MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": main.STUserModel},
    )
    embeddings = []

    class Embedder:
        async def embed(self, texts):
            embeddings.extend(texts)
            return [[0.4, 0.6] for _ in texts]

    monkeypatch.setattr(svc, "_select_embedding_client", lambda _: Embedder())
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _: svc)
    route = "/integration/atomic/memories"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        for kind in (None, "episode", "profile", "knowledge", "social", "behavior"):
            body = {**SCOPE, "text": f"  Fictional harbor {kind}.  ", "day": "2020-02-29"}
            if kind:
                body["memory_type"] = kind
            created = (await client.post(f"{route}/from-chat" if kind else route, json=body)).raise_for_status().json()
            assert created["happened_at"][:10] == body["day"]
            url = f"/memory/{created['id']}"
            snapshot = {"displayed_summary": created["summary"]}
            embeddings.clear()
            for invalid in (None, "reflection", "invalid"):
                assert (await client.patch(url, params=SCOPE, json={**snapshot, "memory_type": invalid})).is_error
            result = (await client.patch(url, params=SCOPE, json={**snapshot, "memory_type": "knowledge"})).raise_for_status().json()
            assert result["memory_type"] == "knowledge"
            for key in ("source_role", "speaker_id", "speaker_label", "happened_at", "approved_at", "memory_ref"):
                assert result[key] == created[key]
            for day in ("2020-02-30", "9999-01-01", "20200229", ""):
                assert (await client.patch(url, params=SCOPE, json={**snapshot, "day": day})).status_code == 422
            for day in ("2021-01-01", None):
                result = (await client.patch(url, params=SCOPE, json={**snapshot, "day": day})).raise_for_status().json()
                assert (result["happened_at"] and result["happened_at"][:10]) == day
                for key in ("summary", "approved_at", "memory_ref", "created_at"):
                    assert result[key] == created[key]
            assert not embeddings
            assert all("previous_summary" not in row for row in (await client.get("/pending", params=SCOPE)).json()["items"]
                       if row["id"] == created["id"])
            saved = (await client.patch(url, params=SCOPE, json={**snapshot, "day": "2022-01-02",
                "summary": "New wording.", "memory_type": "social", "approved": True})).raise_for_status().json()
            assert saved["approved_at"] and saved["summary"] == "New wording." and saved["memory_type"] == "social"
            assert saved["happened_at"][:10] == "2022-01-02" and embeddings == ["New wording."]
            assert (await client.patch(url, params=SCOPE, json={**snapshot, "day": None})).status_code == 409
            assert (await client.get(url, params=SCOPE)).json() == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {}, {"memory_type": "reflection"}, {"memory_type": "episode", "source_role": "assistant"},
    {"memory_type": "episode", "day": "2024-02-30"},
    {"memory_type": "knowledge", "day": "9999-01-01"},
    {"memory_type": "episode", "day": "2024-02-29T00:00:00"},
    {"memory_type": "knowledge", "approved": True}, {"memory_type": "knowledge", "edited_by": "user"},
    {"memory_type": "knowledge", "where": {"soul_id": "OtherSoul"}},
])
async def test_invalid_chat_memory_body_never_reaches_service(gate, monkeypatch, fields):
    monkeypatch.setattr(main, "_get_service_from_payload", lambda _: pytest.fail("invalid body reached service"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.post(
            "/integration/atomic/memories/from-chat", json={**SCOPE, "text": "Fictional", **fields},
        )
    assert response.status_code == 422
    assert main._FORCED_MEMORIZE_INFLIGHT == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status", [
    (HTTPException(status_code=422, detail="Invalid Soul name"), 422),
    (main._owner.OwnerIdentityError("Owner mismatch"), 409),
    (main._owner.OwnerStorageError("Owner unavailable"), 503),
])
async def test_gate_scope_errors_keep_original_response(gate, monkeypatch, error, status):
    def unavailable(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(main, "_sqlite_current_path", unavailable)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.post("/integration/atomic/memories", json={**SCOPE, "text": "Fictional"})
    assert response.status_code == status
    assert main._FORCED_MEMORIZE_INFLIGHT == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_edit_claim_blocks_jobs_and_releases_queued_work(gate, monkeypatch, outcome):
    entered, release = asyncio.Event(), asyncio.Event()
    queued = []
    schedule = main._schedule_auto_memorize
    monkeypatch.setattr(main, "_schedule_auto_memorize", lambda payload, scope: queued.append((payload, scope)) or "launched")
    monkeypatch.setattr(main, "_safe_payload", deepcopy)

    async def create(text, *, where, day):
        assert where == SCOPE and text == "A fictional memory"
        entered.set()
        await release.wait()
        if outcome == "error":
            raise ValueError("Fictional embedding failed")
        return {"id": "m1"}

    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: SimpleNamespace(graph_create_manual_memory=create))
    payload = {"conversation_id": "activity:dm:TestSoul", "user": SCOPE, "conversation": []}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        task = asyncio.create_task(client.post("/integration/atomic/memories", json={**SCOPE, "text": "A fictional memory"}))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert gate in main._FORCED_MEMORIZE_INFLIGHT
            assert main._FORCED_MEMORIZE_INFLIGHT[gate] is None
            failure = {"memorize_failure": {"paused": False, "error": "Interrupted Memorize"}}
            assert main._soul_activity_pause(**SCOPE, state=failure) == "Interrupted Memorize"
            with pytest.raises(HTTPException) as refused:
                await main._memorize_owned(payload, BackgroundTasks(), True)
            assert refused.value.status_code == 409
            response = await client.post("/memorize?rebuild=true", json=payload)
            assert response.status_code == 409
            with pytest.raises(HTTPException) as refused:
                main._consolidation_request_context(payload["conversation_id"], payload)
            assert refused.value.status_code == 409
            assert schedule(payload, {**SCOPE, "conversation_id": payload["conversation_id"]}) == "coalesced"
            assert not queued
            if outcome == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                release.set()
                assert (await task).status_code == (200 if outcome == "success" else 400)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    assert gate not in main._FORCED_MEMORIZE_INFLIGHT
    assert main._FORCED_MEMORIZE_RECHECK == {}
    assert len(queued) == 1


@pytest.mark.asyncio
async def test_rebuild_claim_blocks_http_edit_through_reset_and_reopen(gate, monkeypatch):
    from threading import Event

    main._write_conversation_state("chat:gate", **SCOPE, updates={})
    entered, release = Event(), Event()
    reset = main._memorize_endpoint.reset_soul_db
    def held_reset(*args):
        entered.set()
        assert release.wait(5)
        return reset(*args)
    async def no_memorize(**_kwargs):
        pass
    monkeypatch.setattr(main._memorize_endpoint, "reset_soul_db", held_reset)
    monkeypatch.setattr(main._memorize_endpoint, "run_memorize_segments", no_memorize)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: object())
    monkeypatch.setattr(main, "_safe_payload", deepcopy)
    payload = {"conversation_id": "chat:gate", "user": SCOPE,
               "conversation": [{"role": "user", "content": "Fictional reset"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        task = asyncio.create_task(client.post("/memorize?rebuild=true", json=payload))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            response = await client.post("/integration/atomic/memories", json={**SCOPE, "text": "Fictional edit"})
            assert response.status_code == 409
        finally:
            release.set()
            result = await task
        assert result.status_code == 202, result.text
    assert gate not in main._FORCED_MEMORIZE_INFLIGHT
