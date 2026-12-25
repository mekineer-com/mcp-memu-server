import httpx
import pytest

from app import main
from memu.app.service import MemoryService


SCOPE = {"user_id": "TestOwner", "soul_id": "TestSoul"}
URL = "/integration/atomic/memory-links"
PAIR = {"from": 1, "relation": "causes", "to": 2}


@pytest.fixture
async def client(tmp_path, monkeypatch):
    svc = MemoryService(
        blob_config={"resources_dir": str(tmp_path)},
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": main.STUserModel},
    )
    for summary in ("A gust", "The gate swung open"):
        svc.database.memory_item_repo.create_item(
            summary=summary, memory_type="knowledge", embedding=[1, 0], user_data=SCOPE,
        )
    monkeypatch.setattr(main, "_get_service_from_payload", lambda payload: svc)
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_INFLIGHT", {})
    monkeypatch.setattr(main, "_FORCED_MEMORIZE_RECHECK", {})
    monkeypatch.setattr(main, "_CONSOLIDATION_RUNNING", {})
    monkeypatch.setattr(main, "_MEMORIZE_PROGRESS", {})
    monkeypatch.setattr(main, "_MEMORIZE_CANCEL", set())
    monkeypatch.setitem(main._SHUTDOWN_STATE, "draining", False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as http:
        yield http
    svc.database.close()


async def test_atomic_link_and_exact_chat_read(client):
    for action, changed in (("add", True), ("add", False), ("remove", True), ("remove", False)):
        response = await client.post(URL, params=SCOPE, json={**PAIR, "action": action})
        assert response.status_code == 200, response.text
        assert response.json() == {**PAIR, "changed": changed, "dossier_usages": []}
        read = await client.get("/memory/memory-ref:M2", params={**SCOPE, "include_ignored_mentions": True})
        assert read.json()["memory_links"] == ([{**PAIR, "day": None}] if action == "add" else [])
        assert not main._FORCED_MEMORIZE_INFLIGHT


async def test_link_rejects_bad_input_and_missing_refs(client):
    for fields, status in [
        ({"from": True}, 400), ({"from": "1"}, 400), ({"from": 2}, 400), ({"to": 99}, 404),
        ({"relation": "superseded_by"}, 400), ({"action": "replace"}, 400), ({"updated_at": 123}, 422),
    ]:
        response = await client.post(URL, params=SCOPE, json={**PAIR, "action": "add", **fields})
        assert response.status_code == status, response.text
    assert not main._FORCED_MEMORIZE_INFLIGHT


@pytest.mark.parametrize("job", ["memorize", "consolidation"])
async def test_atomic_link_busy_gate_blocks_writes_not_reads(client, job):
    if job == "memorize":
        main._FORCED_MEMORIZE_INFLIGHT[main._memorize_lock_key(**SCOPE)] = False
    else:
        main._CONSOLIDATION_RUNNING[tuple(SCOPE.values())] = False
    response = await client.post(URL, params=SCOPE, json={**PAIR, "action": "add"})
    assert response.status_code == 409 and "try again" in response.json()["detail"]
    read = await client.get("/memory/memory-ref:M1", params=SCOPE)
    assert read.json()["memory_links"] == []
