import asyncio
from copy import deepcopy
from datetime import UTC, datetime
import json
import sqlite3
from types import SimpleNamespace

import pytest

from app import main
from tests import AnchorService, SavedBatchService
from app.services import apimw, conversation_sources
from app import procedural
from fastapi import HTTPException
from memu.app.retrieve import RetrieveMixin
from memu.database.models import Triple


@pytest.mark.asyncio
@pytest.mark.parametrize("predicate", ["evokes", "causes", "caused_by", "shapes", "shaped_by", "evoked_by"])
async def test_prior_context_renders_current_scoped_rows_without_consuming_selection(tmp_path, monkeypatch, predicate):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:prior-context"
    svc = SavedBatchService.make_engine(scope)
    repo = svc.database.memory_item_repo
    day = datetime(2026, 1, 2, 12, tzinfo=UTC)
    def item(summary, user=scope):
        return repo.create_item(memory_type="knowledge", summary=summary, embedding=[1.0, 0.0],
                                user_data=user, happened_at=day)
    first, seed, last, deleted, merged, superseded = [item(name) for name in (
        "Old selected prose", "Old supporting prose", "Last selected memory", "Deleted prose",
        "Merged prose", "Superseded prose")]
    foreign = item("Other Soul private prose", {"user_id": "TestOwner", "soul_id": "OtherSoul"})
    selection = [{"id": last.id}, {"id": first.id, "via_graph": "evokes",
                  "shaped_by": {"id": seed.id, "predicate": predicate}},
                 *({"id": row.id} for row in (deleted, merged, superseded, foreign)),
                 {"id": "guidance", "memory_type": "procedural", "domain": "mental_health"}]
    main._write_conversation_state(cid, **scope, updates={"prior_context": selection,
        "append_prior_context_ids_since_consolidation": [first.id, last.id]})
    repo.update_item(item_id=first.id, summary="Corrected selected prose")
    repo.update_item(item_id=seed.id, summary="Corrected supporting prose")
    repo.hard_delete_item(deleted.id, where=scope)
    repo.update_item(item_id=merged.id, merged_into=last.id)
    svc.database.triple_repo.add(Triple(subject_id=superseded.id, subject_kind="memory",
        predicate="superseded_by", object_id=last.id, object_kind="memory"), user_data=scope)
    sidecar = tmp_path / "procedural.db"
    with sqlite3.connect(sidecar) as con:
        procedural.ensure_schema(con)
        con.executemany("INSERT INTO procedural_memory_items (id, domain, summary) VALUES (?, ?, ?)",
            [("guidance", "mental_health", "Old curated guidance"),
             ("guidance", "another_domain", "Wrong domain guidance")])
        con.execute("UPDATE procedural_memory_items SET summary = 'Current curated guidance' WHERE domain = 'mental_health'")
    current = apimw.render_prior_context(selection, svc=svc, scope=scope, procedural_db_path=sidecar,
                                        now=datetime(2026, 1, 3, 12, tzinfo=UTC))
    assert "yesterday" in current and "today" not in current
    assert f"    {predicate} " in current
    assert "Corrected selected prose" in current and "Corrected supporting prose" in current
    assert current.index(last.summary) < current.index("Corrected selected prose")
    assert "Current curated guidance" in current
    assert all(text not in current for text in ("Old selected", "Old supporting", "Deleted prose",
        "Merged prose", "Superseded prose", "Other Soul", "Old curated", "Wrong domain"))
    repo.hard_delete_item(seed.id, where=scope)
    with sqlite3.connect(sidecar) as con:
        con.execute("DELETE FROM procedural_memory_items WHERE domain = 'mental_health'")
    current = apimw.render_prior_context(selection, svc=svc, scope=scope, procedural_db_path=sidecar)
    assert "Corrected selected prose" in current and "Corrected supporting" not in current
    assert "guidance" not in current
    absent = tmp_path / "absent.db"
    assert procedural.get_item(absent, domain="mental_health", item_id="guidance") is None
    assert not absent.exists()
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: svc)
    async def retrieve(*_a, **_kw):
        return {"needs_retrieval": False, "items": []}
    monkeypatch.setattr(svc, "retrieve", retrieve)
    out = await main._run_retrieve({"user": scope, "where": {**scope, "id__in": [last.id]},
                                    "conversation_id": cid, "query": "Fictional garden"})
    assert out["prior_context"] == current
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert state["prior_context"] == selection
    with main._sqlite_connect(main._sqlite_current_path(**scope)) as con:
        stored = con.execute("SELECT prior_context FROM conversations WHERE conversation_id = ?", (cid,)).fetchone()[0]
        assert json.loads(stored) == selection and "prose" not in stored
    updated, _, _ = main._turn_state_write(cid, scope["user_id"], scope["soul_id"], "", [], [],
        svc=svc, scope=scope, prepared_annulments=[])
    assert updated["prior_context"] is None
    assert updated["prior_context_ids_since_consolidation"] == [first.id, last.id]
    await main.conversation_turn_undo(cid, {"user": scope, "turn_id": updated["undo_snapshot"]["turn_id"]})
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["prior_context"] is None


@pytest.mark.parametrize("invalid", ["Old prose", ["memory"], [{}], [{"id": ""}],
    [{"id": "memory", "summary": "Duplicated prose"}],
    [{"id": "guidance", "memory_type": "procedural"}],
    [{"id": "memory", "shaped_by": {"id": "seed"}}],
    [{"id": "memory", "memory_type": "knowledge"}], [{"id": "memory", "domain": "mental_health"}]])
def test_prior_context_refuses_nonreference_state_before_writes(invalid):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:invalid-prior-context"
    before = main._write_conversation_state(cid, **scope, updates={})[0]
    with pytest.raises(HTTPException) as failure:
        main._write_conversation_state(cid, **scope, updates={"prior_context": invalid, "memory_cache": ["Must not save"]})
    assert failure.value.status_code == 400
    assert main._load_turn_state_and_soul_card(cid, **scope)[0] == before


@pytest.mark.asyncio
async def test_apimw_synthesis_and_old_only_selection_keep_current_change(tmp_path, monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    svc = SavedBatchService.make_engine(scope)
    earlier, later, keeper = [
        svc.database.memory_item_repo.create_item(
            memory_type="profile", summary=place, embedding=[1., 0.], user_data=scope,
            happened_at=datetime(2026, 2, day, 12, tzinfo=UTC),
        ) for day, place in enumerate(["Lived in Grove", "Moved to Bay", "Now in Bay Town"], 1)
    ]
    svc.database.triple_repo.add(Triple(subject_id=earlier.id, subject_kind="memory",
        predicate="evolved_into", object_id=later.id, object_kind="memory"), user_data=scope)
    items = [svc._model_dump_without_embeddings(item) for item in (later, earlier)]
    items[1]["evolved_into"] = [items[0].copy()]
    async def chat(prompt, **_kwargs):
        assert prompt.count("evolved_into") == prompt.count(earlier.summary) == prompt.count(later.summary) == 1
        assert prompt.index("[2]") < prompt.index("evolved_into") < prompt.index("[1]")
        return '{"prior_context":["2"]}'

    monkeypatch.setattr(svc, "chat", chat)
    monkeypatch.setattr(main, "_require_soul_active", lambda *_args: None)
    result, _, ids = await apimw._apimw_synthesize(
        svc, combined_items=items, state_row={"intentions_active": []}, segment_text="Travel", current_message_text="Where?",
        conversation_id="chat:travel", scope=scope, **scope,
    )
    svc.database.memory_item_repo.update_item(item_id=later.id, merged_into=keeper.id)
    prior = apimw.render_prior_context(
        [{"id": ids[result["prior_context"][0]]}] * 2, svc=svc, scope=scope, procedural_db_path=tmp_path / "unused",
    )
    assert prior.index("2026-02-01") < prior.index("evolved_into") < prior.index("2026-02-03")
    assert prior.count(earlier.summary) == prior.count(keeper.summary) == 1 and later.summary not in prior


@pytest.mark.asyncio
async def test_folded_association_stays_with_story_in_synthesis_and_saved_replay(tmp_path, monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:ferry"
    svc = SavedBatchService.make_engine(scope)
    earlier, other, later, seed = [
        svc.database.memory_item_repo.create_item(
            memory_type="episode", summary=text, embedding=[1., 0.], user_data=scope,
        ) for text in ("Took the ferry", "Picked apples", "Walked home", "Lost the ticket")
    ]
    svc.database.triple_repo.add(Triple(subject_id=earlier.id, subject_kind="memory",
        predicate="evolved_into", object_id=later.id, object_kind="memory"), user_data=scope)
    items = [svc._model_dump_without_embeddings(item) for item in (earlier, other, later)]
    items[0]["evolved_into"] = [items[2].copy()]
    items[2]["shaped_by"] = {**svc._model_dump_without_embeddings(seed), "predicate": "caused_by"}
    prompts = []

    async def chat(prompt, **_kwargs):
        prompts.append(prompt)
        return '{"prior_context":["1","2","3"]}'

    monkeypatch.setattr(svc, "chat", chat)
    monkeypatch.setattr(main, "_require_soul_active", lambda *_args: None)
    main._write_conversation_state(cid, **scope, updates={})
    result, by_id, ids = await apimw._apimw_synthesize(
        svc, combined_items=items, state_row={"intentions_active": []}, segment_text="Travel",
        current_message_text="Where?", conversation_id=cid, scope=scope, **scope,
    )
    await apimw._apimw_persist(result_json=result, items_by_id=by_id, id_map=ids, conversation_id=cid, **scope)
    selection = main._load_turn_state_and_soul_card(cid, **scope)[0]["prior_context"]
    assert selection[2]["shaped_by"] == {"id": seed.id, "predicate": "caused_by"}
    prior = apimw.render_prior_context(selection, svc=svc, scope=scope, procedural_db_path=tmp_path / "unused")
    for text in (prompts[0], prior):
        assert text.count("Walked home") == text.count("Lost the ticket") == 1
        assert "Walked home\n    caused_by" in text
        assert text.index("Lost the ticket") < text.index("Picked apples")


def test_prior_context_normalizes_identifiers_without_mutating_input():
    from app.services.state import normalize_prior_context
    references = [{"id": " memory ", "shaped_by": {"id": " seed ", "predicate": " evokes "}},
                  {"id": " guidance ", "memory_type": " procedural ", "domain": " mental_health "}]
    original = deepcopy(references)
    assert normalize_prior_context(references) == [
        {"id": "memory", "shaped_by": {"id": "seed", "predicate": "evokes"}},
        {"id": "guidance", "memory_type": "procedural", "domain": "mental_health"}]
    assert references == original


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unchanged", "replace", "stale_prior", "paused", "retire"])
async def test_apimw_publishes_only_to_current_state(change):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:apimw-concurrent"
    main._write_conversation_state(cid, **scope, updates={"prior_context": [{"id": "old"}],
        "last_background_error": "apimw_failed: old", "last_background_error_at": "2026-01-01T00:00:00Z"})
    path = main._sqlite_current_path(**scope)
    identity = apimw._apimw_database_identity(path)
    if change == "replace":
        path.rename(path.with_suffix(".old"))
        main._write_conversation_state(cid, **scope, updates={"apimw_subconscious_insight": "New database note"})
    elif change == "stale_prior":
        main._write_conversation_state(cid, **scope, updates={"prior_context": [{"id": "new"}]})
    elif change == "paused":
        main._write_conversation_state(cid, **scope, updates={"memorize_failure": {
            "conversation_id": cid, "paused": True, "targets": {}, "error": "Fictional Memorize failure"}})
    elif change == "retire":
        conversation_sources.retire_sillytavern_source(
            storage_dir=main._get_storage_dir(main._CONFIG), conversation_id=cid, **scope)

    before = main._load_turn_state_and_soul_card(cid, **scope)[0]
    await main._apimw_persist(result_json={"subconscious_insight": "Fictional quiet signal"},
        items_by_id={}, id_map={}, conversation_id=cid, **scope,
        expected_prior_context=[{"id": "old"}], database_identity=identity)
    after = main._load_turn_state_and_soul_card(cid, **scope)[0]
    if change == "unchanged":
        assert after["apimw_subconscious_insight"] == "[subconscious] Fictional quiet signal"
        assert after["last_background_error"] is None
    else:
        assert after == before


@pytest.mark.asyncio
async def test_apimw_launcher_rejects_rebuild_before_worker_start(monkeypatch):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:apimw-before-worker"
    monkeypatch.setattr(main, "_BACKGROUND_TASKS", set())
    monkeypatch.setattr(main, "_APIMW_INFLIGHT", set())
    main._write_conversation_state(cid, **scope, updates={})
    path = main._sqlite_current_path(**scope)
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_a: True)
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: SimpleNamespace(
        list_active_dossiers=lambda *_a: pytest.fail("stale worker must not start provider preparation")))
    assert main._turn_launch_apimw(cid, "TestOwner", "TestSoul", {}, []) == "started"
    tasks = tuple(main._BACKGROUND_TASKS)
    path.rename(path.with_suffix(".old"))
    main._write_conversation_state(cid, **scope, updates={"apimw_subconscious_insight": "New database note"})
    await asyncio.gather(*tasks)
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["apimw_subconscious_insight"] == "New database note"
    assert not main._APIMW_INFLIGHT


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [("TestOwner", "OtherSoul", "shared-chat"),
                                  ("OtherOwner", "TestSoul", "shared-chat"),
                                  ("TestOwner", "TestSoul", "other-chat")])
@pytest.mark.parametrize("fails", [False, True])
async def test_apimw_admission_and_cleanup_are_scoped(monkeypatch, other, fails):
    first = ("TestOwner", "TestSoul", "shared-chat")
    releases = {scope: asyncio.Event() for scope in (first, other)}
    tasks = {}
    monkeypatch.setattr(main, "_APIMW_INFLIGHT", set())
    monkeypatch.setattr(main, "_BACKGROUND_TASKS", set())
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_a: True)
    monkeypatch.setattr(main, "_load_turn_state_and_soul_card", lambda *_a, **_kw: ({}, None, None))
    monkeypatch.setattr(main, "_current_history_for_ai", lambda *_a, **_kw: [])
    monkeypatch.setattr(main, "_get_service_from_payload", lambda *_a, **_kw: None)

    async def run(_payload, *, user_id, soul_id, conversation_id, **_kwargs):
        scope = (user_id, soul_id, conversation_id)
        await releases[scope].wait()
        if fails and scope == first:
            raise RuntimeError("fictional APImw failure")

    def launch(scope):
        uid, sid, cid = scope
        return main._turn_launch_apimw(cid, uid, sid, {}, [])

    monkeypatch.setattr(main, "_run_apimw", run)
    try:
        for scope in (first, other):
            before = set(main._BACKGROUND_TASKS)
            assert launch(scope) == "started"
            tasks[scope] = (main._BACKGROUND_TASKS - before).pop()
            assert launch(scope) == "skipped_inflight"
        releases[first].set()
        await asyncio.gather(tasks[first], return_exceptions=True)
        assert len(main._APIMW_INFLIGHT) == 1
        assert launch(other) == "skipped_inflight"

        def fail_load(*_args, **_kwargs):
            raise sqlite3.OperationalError("fictional state load failure")

        monkeypatch.setattr(main, "_load_turn_state_and_soul_card", fail_load)
        assert launch(first) == "failed_to_start"
        assert len(main._APIMW_INFLIGHT) == 1
        assert launch(other) == "skipped_inflight"
    finally:
        for release in releases.values():
            release.set()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    assert not main._APIMW_INFLIGHT
    assert not main._BACKGROUND_TASKS


@pytest.mark.asyncio
@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("self_turn", [False, True])
async def test_st_apimw_captures_srmm_and_reflection_with_admission_top_k(monkeypatch, cli, self_turn):
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "integrity:fictional-apimw"
    monkeypatch.setattr(main, "_APIMW_INFLIGHT", set())
    entered, release = asyncio.Event(), asyncio.Event()
    services, calls = [], []
    resource_reads, embedded = [], []
    main._write_conversation_state(cid, **scope, updates={})
    monkeypatch.setitem(main._CONFIG, "claude_code", cli)
    monkeypatch.setitem(main._CONFIG, "apimw_test_model", "captured")
    monkeypatch.setattr(main, "_apimw_memory_count_from_cfg", lambda cfg: cfg["apimw_test_k"])
    monkeypatch.setitem(main._CONFIG, "apimw_test_k", 17)
    monkeypatch.setattr(main, "_apimw_random_count_from_cfg", lambda _cfg: 0)

    class Service(AnchorService, RetrieveMixin):
        def __init__(self, operation, payload):
            self.operation = operation
            self.model = main._CONFIG["apimw_test_model"]
            self._claude_code = cli if operation in {"retrieve", "other_reply"} else False
            config = payload.get("retrieve_config", {})
            self.retrieve_config = SimpleNamespace(
                item=SimpleNamespace(top_k=config.get("item", {}).get("top_k")),
                resource=SimpleNamespace(top_k=config.get("resource", {}).get("top_k", 5)),
            )
            self._resource_caption_embedding_cache = {}
            self._select_embedding_client = lambda _context: self

        async def embed(self, texts, **kwargs):
            embedded.append(texts)
            return [[1.0, 0.0] for _ in texts]

        def list_active_dossiers(self, _scope):
            return []

        def build_dossier_index(self, *_args, **_kwargs):
            return ""

        async def chat(self, prompt, **kwargs):
            calls.append((self, kwargs))
            return '{"prior_context":[],"subconscious_insight":"A quiet signal."}'

    def construct(payload, *, operation=None):
        assert operation in {"retrieve", "other_reply" if self_turn else "st_reply"}
        assert payload["user"] == scope
        assert "llm_profiles" not in payload and "claude_code" not in payload
        if operation == "retrieve":
            assert payload["retrieve_config"]["category"]["top_k"] == 5
            assert "srmm" not in payload
        elif not self_turn:
            assert payload["srmm"] == "config"
        else:
            assert "srmm" not in payload
        service = Service(operation, payload)
        services.append(service)
        return service

    async def retrieve(payload, *, service, **kwargs):
        assert service is services[0]
        assert service.operation == "retrieve" and service._claude_code is cli
        assert service.retrieve_config.item.top_k == 17
        assert payload["retrieve_config"]["item"]["top_k"] == 17
        assert "llm_profiles" not in payload and "claude_code" not in payload
        assert payload["force_retrieve"] is True
        entered.set()
        await release.wait()

        def list_resources(where):
            resource_reads.append(where)
            return {"photo": SimpleNamespace(modality="image", embedding=[1.0, 0.0], caption="target")}

        state = {
            "needs_retrieval": True,
            "visual_memory_query": "target",
            "new_message": payload["query"],
            "where": scope,
            "store": SimpleNamespace(
                resource_repo=SimpleNamespace(list_resources=list_resources),
                memory_category_repo=SimpleNamespace(list_categories=lambda _where: {}),
                memory_item_repo=SimpleNamespace(list_items=lambda *_args, **_kwargs: {}),
            ),
        }
        await service._rag_item_sufficiency(state, None)
        await service._rag_recall_resources(state, None)
        return {"result": service._rag_build_context(state, None)["response"]}

    monkeypatch.setattr(main, "_get_service_from_payload", construct)
    monkeypatch.setattr(main, "_run_retrieve", retrieve)
    monkeypatch.setattr(main, "_apimw_cadence_due", lambda *_args: True)
    monkeypatch.setattr(main, "_current_history_for_ai", lambda _cid, _uid, _sid, history, _state, **_kw: history)
    monkeypatch.setattr(main, "_load_cross_tail_for_ai", lambda **_kw: [])
    monkeypatch.setattr(main, "_soul_activity_pause", lambda *_args: None)
    monkeypatch.setattr(main, "_require_soul_active", lambda *_args: None)
    monkeypatch.setattr(main, "_clear_background_error_if_apimw_owned", lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "_set_background_error", lambda *_a, **_kw: pytest.fail("APImw unexpectedly failed"))
    payload = {"user": scope, "message": "Inspect a fictional garden.",
               "llm_profiles": {"default": {"chat_model": "old-reply"}}, "claude_code": not cli,
               "retrieve_config": {"item": {"top_k": 1}, "category": {"top_k": 5}, "resource": {"top_k": 3}}}
    payload.update({"self_turn_directive": "Inspect the garden privately"} if self_turn else {"srmm": "config"})
    original = deepcopy(payload)
    before = set(main._BACKGROUND_TASKS)
    assert main._turn_launch_apimw(cid, "TestOwner", "TestSoul", payload, []) == "started"
    tasks = main._BACKGROUND_TASKS - before
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        main._CONFIG["apimw_test_model"] = "later"
        main._CONFIG["apimw_test_k"] = 3
        main._CONFIG["claude_code"] = not cli
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert len(services) == 2
    assert services[1].operation == ("other_reply" if self_turn else "st_reply")
    assert services[1]._claude_code is (cli if self_turn else False)
    assert calls[0][0] is services[1] and calls[0][1]["profile"] is None
    assert [service.model for service in services] == ["captured", "captured"]
    state = main._load_turn_state_and_soul_card(cid, **scope)[0]
    assert state["apimw_subconscious_insight"] == "[subconscious] A quiet signal."
    assert payload == original
    assert not main._APIMW_INFLIGHT
    assert resource_reads == []
    assert embedded == []
