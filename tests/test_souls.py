import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import PureWindowsPath
from threading import Barrier
from time import sleep

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app import config, main
from app.services import free_turn, memorize_endpoint, owner, payload, souls
from app.services.mentra_routes import register_mentra_routes


def client_for(tmp_path, *, with_owner=True):
    cfg = {
        "storage": {"metadata_store": {"dsn": f"sqlite:///{tmp_path / 'memu.db'}"}},
        "mentra": {},
    }
    app = FastAPI()
    souls.register_soul_routes(app, get_config=lambda: cfg)
    owner.register_owner_routes(app, get_config=lambda: cfg)
    register_mentra_routes(app, get_config=lambda: cfg, read_config=lambda: cfg, get_activity_pause=lambda *_args: None)
    if with_owner:
        owner.create_owner(cfg, "TestOwner")
    return TestClient(app), cfg


def post(client, name, consent=False, path="/souls", headers=None):
    return client.post(path, json={"soul_id": name, "use_existing": consent}, headers=headers)


def test_settings_for_another_soul_do_not_wait_for_a_busy_database(tmp_path):
    client, cfg = client_for(tmp_path)
    post(client, "Fable")
    post(client, "Nimbus")
    path = souls._path(cfg, "Fable")
    assert souls.soul_db_lock(path) is souls.soul_db_lock(path.with_name("fable.db"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        with souls.soul_db_lock(path):
            response = pool.submit(client.patch, "/souls/Nimbus/settings", json={"mental_health_addon": True}).result(timeout=2)
            assert response.json() == {"settings": {"mental_health_addon": True}}
    assert client.get("/souls/Fable/settings").json() == {"settings": {}}


def test_read_soul_settings_does_not_create_missing_database(tmp_path):
    path = tmp_path / "MissingSoul.db"
    assert souls.read_soul_settings(path) == {}
    assert not path.exists()


def test_soul_settings_are_sparse_persistent_and_soul_scoped(tmp_path):
    client, _ = client_for(tmp_path)
    for name in ("TestSoul", "OtherSoul"):
        assert post(client, name).status_code == 200
    path = tmp_path / "TestSoul.db"
    original = path.read_bytes()
    endpoint = "/souls/TestSoul/settings"
    assert client.get(endpoint).json() == {"settings": {}}
    assert client.patch(endpoint, json={}).json() == {"settings": {}}
    assert path.read_bytes() == original
    with sqlite3.connect(path) as con:
        assert not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'soul_settings'").fetchone()
    for enabled in (False, True):
        expected = {"settings": {"mental_health_addon": enabled}}
        assert client.patch(endpoint, json=expected["settings"]).json() == expected
        assert client.get(endpoint).json() == expected
        assert client.get("/souls/OtherSoul/settings").json() == {"settings": {}}
        # A new client reads the durable singleton, not client/process cache state.
        fresh, _ = client_for(tmp_path, with_owner=False)
        assert fresh.get(endpoint).json() == expected
        with sqlite3.connect(path) as con:
            rows = con.execute("SELECT id, settings FROM soul_settings").fetchall()
        assert rows == [(1, json.dumps(expected["settings"]))]


@pytest.mark.parametrize("body", [
    {"mental_health_addon": value} for value in (None, 0, 1, "true", "false", [], {})
] + [{"unknown": True}, {"mental_health_addon": True, "unknown": False}, [], None])
def test_soul_settings_patch_rejects_invalid_values_without_writes(tmp_path, body):
    client, _ = client_for(tmp_path)
    post(client, "TestSoul")
    path = tmp_path / "TestSoul.db"
    original = path.read_bytes()
    assert client.patch("/souls/TestSoul/settings", content=json.dumps(body),
                        headers={"content-type": "application/json"}).status_code == 422
    assert path.read_bytes() == original


def test_settings_requests_never_create_missing_or_alias_souls(tmp_path):
    client, _ = client_for(tmp_path)
    post(client, "TestSoul")
    (tmp_path / "Linked.db").symlink_to(tmp_path / "TestSoul.db")
    original = (tmp_path / "TestSoul.db").read_bytes()
    before = set(tmp_path.iterdir())
    for name, status in (("MissingSoul", 404), ("testsoul", 409), ("memu", 409), ("Linked", 409)):
        endpoint = f"/souls/{name}/settings"
        assert client.get(endpoint).status_code == status
        assert client.patch(endpoint, json={"mental_health_addon": True}).status_code == status
    assert set(tmp_path.iterdir()) == before
    assert (tmp_path / "TestSoul.db").read_bytes() == original


@pytest.mark.parametrize("saved", [False, True])
def test_soul_settings_initialization_preserves_saved_choice(tmp_path, saved):
    client, _ = client_for(tmp_path)
    post(client, "TestSoul")
    endpoint = "/souls/TestSoul/settings"
    expected = {"settings": {"mental_health_addon": saved}}
    assert client.patch(endpoint + "?initialize_only=true", json=expected["settings"]).json() == expected
    assert client.patch(endpoint + "?initialize_only=true", json={"mental_health_addon": not saved}).json() == expected
    assert client.patch(endpoint, json={}).json() == expected


@pytest.mark.parametrize("both_initialize", [False, True])
def test_soul_settings_initialization_race_is_atomic(tmp_path, both_initialize):
    client, _ = client_for(tmp_path)
    post(client, "TestSoul")
    barrier = Barrier(2)
    endpoint = "/souls/TestSoul/settings"

    def save(initialize):
        barrier.wait(timeout=5)
        response = client.patch(
            endpoint, params={"initialize_only": initialize or both_initialize},
            json={"mental_health_addon": initialize},
        )
        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, (False, True)))
    final = client.get(endpoint).json()
    if both_initialize:
        assert results[0] == results[1] == final
    else:
        assert final == {"settings": {"mental_health_addon": False}}


@pytest.mark.asyncio
async def test_runtime_undo_preserves_soul_settings():
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    cid = "chat:settings-undo"
    main._write_conversation_state(cid, **scope, updates={
        "memory_cache": ["before", "latest"],
        "undo_snapshot": {"turn_id": "settings-turn", "memory_cache_entry": "latest", "annulled_intentions": []},
    })
    client = TestClient(main.app)
    endpoint = "/souls/TestSoul/settings"
    assert client.patch(endpoint, json={"mental_health_addon": True}).status_code == 200
    assert await main.conversation_turn_undo(cid, {"user": scope, "turn_id": "settings-turn"}) == {"status": "restored"}
    assert client.get(endpoint).json() == {"settings": {"mental_health_addon": True}}
    assert main._load_turn_state_and_soul_card(cid, **scope)[0]["memory_cache"] == ["before"]


def test_exact_names_discovery_and_confirmation(tmp_path, monkeypatch):
    client, cfg = client_for(tmp_path)
    names = ["TestSoul", "Henrietta Jones", "Henrietta_Jones", "Écho!"]
    for name in names:
        assert post(client, f" {name} ").json() == {"soul_id": name, "created": True}
        assert (tmp_path / f"{name}.db").exists()
        assert post(client, name).json()["detail"]["reason"] == "existing_exact"
        assert post(client, name, True).json() == {"soul_id": name, "created": False}
    soul_bytes = (tmp_path / "TestSoul.db").read_bytes()
    assert post(client, "TestSoul", True).json()["created"] is False
    assert (tmp_path / "TestSoul.db").read_bytes() == soul_bytes

    (tmp_path / "memu.db").write_bytes(b"base")
    assert post(client, "memu", True).status_code == 409
    (tmp_path / "Linked.db").symlink_to(tmp_path / "TestSoul.db")
    assert post(client, "Linked", True).status_code == 409
    (tmp_path / "Unreadable.db").write_bytes(b"not sqlite")
    cfg["procedural"] = {"db_path": str(tmp_path / "Reference.db")}
    (tmp_path / "Reference.db").write_bytes(b"procedural")
    assert post(client, "Reference", True).status_code == 409
    with pytest.raises(config.SoulIdError, match="procedural database"):
        config.sqlite_dsn_for_scope(cfg, cfg["storage"]["metadata_store"]["dsn"],
                                   {"user_id": "TestOwner", "soul_id": "Reference"})
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("discovery opened a DB")))
    assert client.get("/souls").json() == {"souls": sorted(names + ["Unreadable"])}
    chat_dir, _, _ = memorize_endpoint.resolve_chat_storage_dir(tmp_path, "TestOwner", "Henrietta Jones", "chat")
    assert chat_dir.name.startswith("Henrietta Jones_")
    assert config.soul_gen_config_path({}, "TestOwner", "Henrietta Jones").name == "TestOwner__Henrietta Jones.gen.json"


def test_soul_names_are_unique_ignoring_case(tmp_path):
    client, cfg = client_for(tmp_path)
    assert post(client, "TestSoul").status_code == 200

    conflict = post(client, "testSoul")
    assert conflict.status_code == 409
    assert conflict.json()["detail"] == "Soul name is already taken as 'TestSoul'"
    with pytest.raises(config.SoulNameConflictError, match="taken as 'TestSoul'"):
        config.sqlite_dsn_for_scope(
            cfg,
            cfg["storage"]["metadata_store"]["dsn"],
            {"user_id": "TestOwner", "soul_id": "testSoul"},
        )
    assert not (tmp_path / "testSoul.db").exists()


@pytest.mark.parametrize("name", ["TestOwner", "testowner"])
def test_soul_name_must_differ_from_owner(tmp_path, name):
    client, _ = client_for(tmp_path)
    response = post(client, name)
    assert response.status_code == 422
    assert response.json()["detail"] == "Soul name must differ from the owner name"
    assert not list(tmp_path.glob("*.db"))


def test_windows_sqlite_dsn_keeps_drive_path_shape():
    assert config.sqlite_dsn_from_path(PureWindowsPath("C:/Users/Test/TestSoul.db")) == (
        "sqlite:///C:/Users/Test/TestSoul.db"
    )


@pytest.mark.parametrize("name", [
    "", " ", ".", "..", "bad/name", "bad\\name", "bad*name", "bad?name", "bad[name",
    'bad:name', 'bad"name', "bad<name", "bad>name", "bad|name", "bad.", "CON", "com1.txt",
    "bad\x00name", "é" * 41,
])
def test_invalid_names_fail_without_creating_a_database(tmp_path, name):
    client, _ = client_for(tmp_path)
    assert post(client, name).status_code == 422
    assert not list(tmp_path.glob("*.db"))


def test_mentra_alias_uses_same_contract_without_enable_setting(tmp_path):
    client, cfg = client_for(tmp_path, with_owner=False)
    alias = "/integration/mentra/souls"
    owner_alias = "/integration/mentra/owner"
    assert client.get(owner_alias).json() == {"user_id": None}
    assert post(client, "Echo", path=alias).status_code == 409

    assert client.get("/owner").json() == {"user_id": None}
    assert client.post("/owner", json={"user_id": " Fictional User "}).json() == {
        "user_id": "Fictional User",
        "created": True,
    }
    assert post(client, "Echo", path=alias).json()["created"] is True
    assert client.get("/souls/Echo").json()["user_name"] == "Fictional User"
    assert client.get(alias).json() == {"souls": ["Echo"]}
    assert client.get(owner_alias).json() == {"user_id": "Fictional User"}
    assert client.post(owner_alias, json={"user_id": "Other"}).status_code == 405


def test_concurrent_creation_never_overwrites(tmp_path):
    client, _ = client_for(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: post(client, "Parallel Soul", True), range(2)))
    assert sorted(response.json()["created"] for response in responses) == [False, True]
    with sqlite3.connect(tmp_path / "Parallel Soul.db") as con:
        assert con.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert con.execute("PRAGMA user_version").fetchone() == (1,)


def test_publication_uses_reopenable_temporary_file_and_cleans_it(tmp_path, monkeypatch):
    named_temporary_file = souls.tempfile.NamedTemporaryFile
    options = {}

    def tracked_temporary_file(*args, **kwargs):
        options.update(kwargs)
        return named_temporary_file(*args, **kwargs)

    monkeypatch.setattr(souls.tempfile, "NamedTemporaryFile", tracked_temporary_file)
    path = tmp_path / "Portable Soul.db"

    assert souls.publish_soul_db(path, "TestOwner") is True
    assert options["delete_on_close"] is False
    assert path.is_file()
    assert list(tmp_path.glob("*.tmp")) == []
    assert souls.read_soul_name(path) == "TestOwner"


@pytest.mark.parametrize("path", ["/souls", "/integration/mentra/souls"])
@pytest.mark.parametrize("consent", [False, True])
def test_new_names_use_owner_and_existing_names_are_immutable(tmp_path, path, consent):
    client, _cfg = client_for(tmp_path)
    for soul_id in ("FirstSoul", "SecondSoul"):
        assert client.post(path, json={
            "soul_id": soul_id, "user_name": "UnusedClientName", "use_existing": consent,
        }).status_code == 200
        assert client.get(f"/souls/{soul_id}").json() == {"soul_id": soul_id, "user_name": "TestOwner"}
    db_path = tmp_path / "ExistingSoul.db"
    souls.publish_soul_db(db_path, "ExistingHuman")
    before = db_path.read_bytes()
    assert post(client, "ExistingSoul", True, path=path).json()["created"] is False
    assert client.get("/souls/ExistingSoul").json()["user_name"] == "ExistingHuman"
    assert db_path.read_bytes() == before


def test_optional_narrative_read_is_live_scoped_and_unpaid(tmp_path):
    client, _cfg = client_for(tmp_path)
    for name in ("FirstSoul", "SecondSoul"):
        assert post(client, name).status_code == 200
    with sqlite3.connect(tmp_path / "FirstSoul.db") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE soul_state SET narrative_self = 'I enjoy painting.' WHERE id = 1")
        writer.commit()
        assert "narrative_self" not in client.get("/souls/FirstSoul").json()
        assert client.get("/souls/FirstSoul?include_narrative=true").json()["narrative_self"] == "I enjoy painting."
        assert client.get("/souls/SecondSoul?include_narrative=true").json()["narrative_self"] == ""
        writer.execute("UPDATE soul_state SET narrative_self = 'I enjoy painting and walking.' WHERE id = 1")
        writer.commit()
        assert client.get("/souls/FirstSoul?include_narrative=true").json()["narrative_self"] == "I enjoy painting and walking."
    assert client.get("/souls/AbsentSoul?include_narrative=true").status_code == 409
    assert not (tmp_path / "AbsentSoul.db").exists()


@pytest.mark.parametrize("state", ["missing", "no_table", "no_column", "no_row", "blank"])
def test_metadata_refuses_missing_binding_without_writing_or_migrating(tmp_path, state):
    client, _cfg = client_for(tmp_path)
    path = tmp_path / "Unbound.db"
    if state != "missing":
        with sqlite3.connect(path) as con:
            if state != "no_table":
                con.execute("CREATE TABLE soul_state (id INTEGER PRIMARY KEY" +
                            (", user_name TEXT" if state != "no_column" else "") + ")")
                if state == "blank":
                    con.execute("INSERT INTO soul_state VALUES (1, '')")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert client.get("/souls/Unbound").status_code == 409
    if state != "missing":
        assert client.post("/souls", json={
            "soul_id": "Unbound", "user_name": "DoNotSeed", "use_existing": True,
        }).status_code == 409
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("bound", [False, True])
def test_metadata_stopped_wal_read_preserves_saved_files(tmp_path, bound):
    client, _cfg = client_for(tmp_path)
    path = tmp_path / "WalSoul.db"
    if bound:
        souls.publish_soul_db(path, "TestHuman")
    con = sqlite3.connect(path)
    if not bound:
        con.execute("CREATE TABLE soul_state (id INTEGER PRIMARY KEY)")
        con.commit()
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert not any(name.endswith(("-wal", "-shm")) for name in before)
    response = client.get("/souls/WalSoul")
    assert response.status_code == (200 if bound else 409)
    if bound:
        assert response.json()["user_name"] == "TestHuman"
    side_files = {f"{path.name}-wal", f"{path.name}-shm"}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()
            if p.is_file() and p.name not in side_files} == before


def test_name_lookup_reads_committed_wal_without_writing(tmp_path):
    path = tmp_path / "WalSoul.db"
    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE soul_state (id INTEGER PRIMARY KEY, user_name TEXT)")
        writer.execute("INSERT INTO soul_state VALUES (1, 'TestHuman')")
        writer.commit()
        wal = path.with_name(f"{path.name}-wal")
        before_main, before_wal = path.read_bytes(), wal.read_bytes()
        assert souls.read_soul_name(path) == "TestHuman"
        assert path.read_bytes() == before_main
        assert wal.read_bytes() == before_wal
    finally:
        writer.close()


def test_non_file_soul_occupant_is_rejected(tmp_path):
    client, cfg = client_for(tmp_path)
    occupant = tmp_path / "Occupied Soul.db"
    occupant.mkdir()

    assert post(client, "Occupied Soul").status_code == 409
    assert post(client, "Occupied Soul", True).status_code == 409
    with pytest.raises(config.SoulIdError, match="must be a file"):
        config.sqlite_dsn_for_scope(
            cfg,
            cfg["storage"]["metadata_store"]["dsn"],
            {"user_id": "TestOwner", "soul_id": "Occupied Soul"},
        )
    assert occupant.is_dir()


def test_concurrent_case_variants_publish_only_one_soul(tmp_path, monkeypatch):
    client, cfg = client_for(tmp_path)
    publish = souls.publish_soul_db

    def delayed_publish(path, user_name):
        sleep(0.05)
        return publish(path, user_name)

    monkeypatch.setattr(souls, "publish_soul_db", delayed_publish)
    names = ["AuditSoul", "auditsoul"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda name: post(client, name, True), names))

    assert sorted(response.status_code for response in responses) == [200, 409]
    winner = names[next(i for i, response in enumerate(responses) if response.status_code == 200)]
    assert [path.name for path in tmp_path.glob("*.db")] == [f"{winner}.db"]
    dsn = config.sqlite_dsn_for_scope(
        cfg,
        cfg["storage"]["metadata_store"]["dsn"],
        {"user_id": "TestOwner", "soul_id": winner},
    )
    assert config.sqlite_file_from_dsn(dsn) == tmp_path / f"{winner}.db"


def test_failed_creation_publishes_nothing_and_can_retry(tmp_path, monkeypatch):
    client, cfg = client_for(tmp_path)
    before = set(tmp_path.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("failed")))
        with pytest.raises(sqlite3.OperationalError):
            souls.create_soul(cfg, souls.SoulCreate(soul_id="Retry Soul", use_existing=False))
    assert set(tmp_path.iterdir()) == before
    assert post(client, "Retry Soul").json()["created"] is True


def test_unknown_scoped_soul_is_rejected_without_publication(tmp_path):
    _, cfg = client_for(tmp_path)
    base = cfg["storage"]["metadata_store"]["dsn"]
    with pytest.raises(config.SoulIdError, match="does not exist"):
        config.sqlite_dsn_for_scope(cfg, base, {"user_id": "TestOwner", "soul_id": "First Soul"})
    assert not (tmp_path / "First Soul.db").exists()
    with pytest.raises(config.SoulIdError, match="reserved"):
        config.sqlite_dsn_for_scope(cfg, base, {"user_id": "TestOwner", "soul_id": "memu"})
    with pytest.raises(HTTPException) as reserved:
        main._get_service_from_payload({"user": {"user_id": "TestOwner", "soul_id": "memu"}})
    assert reserved.value.status_code == 422


def test_discovery_reports_unreadable_directory(tmp_path, monkeypatch):
    client, _ = client_for(tmp_path)
    monkeypatch.setattr(type(tmp_path), "iterdir", lambda *_: (_ for _ in ()).throw(PermissionError("no access")))
    assert client.get("/souls").status_code == 503


def test_invalid_scope_is_a_client_error_and_free_turn_skips_base_db(tmp_path):
    with pytest.raises(HTTPException) as invalid:
        payload._extract_scope({"soul_id": "bad/name"})
    assert invalid.value.status_code == 422

    base = tmp_path / "memu.db"
    soul = tmp_path / "TestSoul.db"
    base.touch()
    soul.touch()
    assert free_turn._free_turn_followup_db_paths(
        storage_status={"dsn": f"sqlite:///{base}"},
        config={"storage": {"sqlite_dir": str(tmp_path)}},
        sqlite_dir_from_cfg=lambda *_a, **_k: tmp_path,
    ) == [soul]
