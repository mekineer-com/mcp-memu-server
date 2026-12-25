import json
import sqlite3

import pytest

import migrate_release


def test_only_legacy_corrections_change_predicate(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda *_args: None)
    with sqlite3.connect(database) as con:
        con.execute("CREATE TABLE memory_items (id TEXT, memory_type TEXT, extra JSON)")
        con.execute("CREATE TABLE triples (subject_id TEXT, subject_kind TEXT, predicate TEXT, properties JSON, "
                    "object_id TEXT, object_kind TEXT)")
        con.executemany("INSERT INTO memory_items VALUES (?, ?, '{}')", [
            ("mistake", "knowledge"), ("growth", "narrative_self"), ("change", "profile"), ("repair", "profile"),
        ])
        con.executemany("INSERT INTO triples VALUES (?, 'memory', 'evolved_into', ?, 'next', 'memory')", [
            ("mistake", None), ("growth", "{}"), ("change", '{"source":"compare"}'), ("repair", '{"source":"atomic"}'),
        ])
    migrate_release.migrate_database(database, "fictional-profile")
    with sqlite3.connect(database) as con:
        con.execute("INSERT INTO triples VALUES ('later', 'memory', 'evolved_into', '{}', 'next', 'memory')")
        con.execute("INSERT INTO memory_items VALUES ('later', 'profile', '{}')")
    migrate_release.migrate_database(database, "fictional-profile")
    with sqlite3.connect(database) as con:
        assert dict(con.execute("SELECT subject_id, predicate FROM triples")) == {
            "mistake": "superseded_by", "growth": "evolved_into",
            "change": "evolved_into", "repair": "evolved_into", "later": "evolved_into",
        }


def test_forward_links_upgrade_preserves_history_after_correction_upgrade(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda *_args: None)
    with sqlite3.connect(database) as con:
        con.execute("CREATE TABLE memory_items (id TEXT, memory_type TEXT, extra JSON)")
        con.execute("""CREATE TABLE triples (
            id TEXT, subject_id TEXT, predicate TEXT, object_id TEXT, subject_kind TEXT, object_kind TEXT,
            source_memory_id TEXT, properties JSON, confidence REAL, valid_from TEXT, valid_to TEXT
        )""")
        con.executemany("""INSERT INTO triples VALUES (?, 'outcome', ?, 'origin', ?, ?,
            'outcome', '{"source":"weekly"}', 0.8, '2025-04-01', ?)""", [
            ("a", "caused_by", "memory", "memory", None),
            ("b", "shaped_by", "memory", "memory", "2025-05-01"),
            ("c", "caused_by", "memory", "entity", None),
            ("d", "shaped_by", "entity", "memory", None),
            ("e", "evokes", "memory", "memory", None),
            ("f", "causes", "memory", "memory", None),
        ])
        before = con.execute("SELECT * FROM triples ORDER BY id").fetchall()
    migrate_release.migrate_database(database, "fictional-profile", migrations=(
        ("2026-12-24-separate-corrections", migrate_release._separate_corrections),
    ))
    expected = [
        ("a", "origin", "causes", "outcome", *before[0][4:]),
        ("b", "origin", "shapes", "outcome", *before[1][4:]),
        *before[2:],
    ]
    for _ in range(2):
        migrate_release.migrate_database(database, "fictional-profile")
        with sqlite3.connect(database) as con:
            assert con.execute("SELECT * FROM triples ORDER BY id").fetchall() == expected


def test_prior_context_upgrade_expires_only_legacy_queue_and_preserves_evidence(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    selection = [{"id": "selected-memory", "shaped_by": {"id": "seed", "predicate": "evokes"}},
                 {"id": "guidance", "memory_type": "procedural", "domain": "mental_health"}]
    with sqlite3.connect(database) as con:
        con.execute("CREATE TABLE conversations (conversation_id TEXT PRIMARY KEY, prior_context TEXT, undo_snapshot TEXT)")
        con.executemany("INSERT INTO conversations VALUES (?, ?, 'Keep Undo')", [
            ("legacy", "[knowledge] (today) Old queued prose"), ("empty", ""),
            ("malformed", json.dumps([{"id": ""}])), ("json_prose", json.dumps("Old queued prose")),
            ("current", json.dumps(selection)), ("absent", None)])
        con.execute("CREATE TABLE soul_state (id INTEGER, prior_context_ids_since_consolidation TEXT)")
        con.execute("INSERT INTO soul_state VALUES (1, '[\"selected-memory\"]')")
        con.execute("CREATE TABLE resources (id TEXT, memory_prior_context TEXT)")
        con.execute("INSERT INTO resources VALUES ('evidence', '[\"selected-memory\"]')")
        con.execute("CREATE TABLE memory_items (id TEXT, summary TEXT, extra TEXT)")
        con.execute("INSERT INTO memory_items VALUES ('selected-memory', 'Keep memory prose', '{}')")
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda *_args: None)
    migrate_release.migrate_database(database, "fictional-profile")
    with sqlite3.connect(database) as con:
        rows = dict(con.execute("SELECT conversation_id, prior_context FROM conversations"))
        assert rows["legacy"] is rows["empty"] is rows["absent"] is None
        assert rows["malformed"] is rows["json_prose"] is None
        assert json.loads(rows["current"]) == selection
        assert con.execute("SELECT DISTINCT undo_snapshot FROM conversations").fetchall() == [("Keep Undo",)]
        assert con.execute("SELECT prior_context_ids_since_consolidation FROM soul_state").fetchone()[0] == '["selected-memory"]'
        assert con.execute("SELECT memory_prior_context FROM resources").fetchone()[0] == '["selected-memory"]'
        assert con.execute("SELECT summary FROM memory_items").fetchone()[0] == "Keep memory prose"
        con.execute("UPDATE conversations SET prior_context = ? WHERE conversation_id = 'legacy'", (json.dumps(selection),))
    migrate_release.migrate_database(database, "fictional-profile")
    with sqlite3.connect(database) as con:
        assert json.loads(con.execute("SELECT prior_context FROM conversations WHERE conversation_id = 'legacy'").fetchone()[0]) == selection


@pytest.mark.parametrize("legacy", [False, True])
def test_subconscious_insight_migration_preserves_state_and_memory_metadata(tmp_path, monkeypatch, legacy):
    database = tmp_path / "FictionalSoul.db"
    field = "apimw_message_to_self" if legacy else "apimw_subconscious_insight"
    with sqlite3.connect(database) as connection:
        connection.execute(f"CREATE TABLE soul_state (id INTEGER PRIMARY KEY, {field} TEXT)")
        connection.execute("INSERT INTO soul_state VALUES (1, '[subconscious] A quiet pattern')")
        connection.execute("CREATE TABLE memory_items (id INTEGER PRIMARY KEY, extra JSON)")
        connection.execute("INSERT INTO memory_items VALUES (1, ?)", (json.dumps({field: True, "retained": "evidence"}),))
        connection.execute("INSERT INTO memory_items VALUES (2, ?)", (json.dumps({"retained": "other"}),))
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda *_args: None)

    migrate_release.migrate_database(database, "fictional-profile")
    migrate_release.migrate_database(database, "fictional-profile")

    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(soul_state)")}
        assert "apimw_message_to_self" not in columns
        assert connection.execute("SELECT apimw_subconscious_insight FROM soul_state").fetchone()[0] == "[subconscious] A quiet pattern"
        assert json.loads(connection.execute("SELECT extra FROM memory_items WHERE id = 1").fetchone()[0]) == {
            "apimw_subconscious_insight": True, "retained": "evidence",
        }
        assert json.loads(connection.execute("SELECT extra FROM memory_items WHERE id = 1").fetchone()[0])["apimw_subconscious_insight"] is True
        assert json.loads(connection.execute("SELECT extra FROM memory_items WHERE id = 2").fetchone()[0]) == {"retained": "other"}


def test_release_upgrade_runs_before_current_schema_initialization(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE fictional_value (value TEXT)")
        connection.execute("INSERT INTO fictional_value VALUES ('preserved')")

    def initialize(path, _profile):
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT value, new_value FROM fictional_value").fetchone() == ("preserved", "upgraded")

    def upgrade(connection):
        connection.execute("ALTER TABLE fictional_value ADD COLUMN new_value TEXT DEFAULT 'upgraded'")

    monkeypatch.setattr(migrate_release, "_initialize_schema", initialize)
    migrate_release.migrate_database(database, "fictional-profile", (("fictional-format-v1", upgrade),))
    migrate_release.migrate_database(database, "fictional-profile", (("fictional-format-v1", upgrade),))


def test_release_data_migration_is_marked_and_rerunnable(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda path, _profile: path.touch())
    calls = []

    def migration(connection):
        calls.append(True)
        connection.execute("CREATE TABLE fictional_value (value TEXT)")

    migrations = (("fictional-v1", migration),)
    migrate_release.migrate_database(database, "gemini-embedding-2-preview:3072", migrations)
    migrate_release.migrate_database(database, "gemini-embedding-2-preview:3072", migrations)

    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT migration_id FROM openalma_release_migrations"
        ).fetchall() == [("fictional-v1",)]
    assert calls == [True]


def test_failed_release_data_migration_rolls_back_schema_and_ledger(tmp_path, monkeypatch):
    database = tmp_path / "FictionalSoul.db"
    monkeypatch.setattr(migrate_release, "_initialize_schema", lambda path, _profile: path.touch())

    def migration(connection):
        connection.execute("CREATE TABLE unfinished_value (value TEXT)")
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        migrate_release.migrate_database(database, "gemini-embedding-2:3072", (("bad-v1", migration),))

    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'unfinished_value'"
        ).fetchone() is None
        assert connection.execute(
            "SELECT migration_id FROM openalma_release_migrations"
        ).fetchall() == []


def test_soul_databases_excludes_base_hidden_and_symlink(tmp_path):
    base = tmp_path / "memu.db"
    soul = tmp_path / "Fictional Soul.db"
    hidden = tmp_path / ".replacement.db"
    procedural = tmp_path / "procedural.db"
    for path in (base, soul, hidden, procedural):
        path.touch()
    (tmp_path / "Linked.db").symlink_to(soul)
    config = {
        "llm": {"embedding": {}},
        "storage": {
            "sqlite_dir": str(tmp_path),
            "metadata_store": {"dsn": f"sqlite:///{base}"},
        },
        "procedural": {"db_path": str(procedural)},
    }

    assert migrate_release.soul_databases(config) == [soul]


def test_release_migration_accepts_no_souls_and_derives_profile(tmp_path, monkeypatch, capsys):
    config = {
        "llm": {"embedding": {}},
        "storage": {
            "sqlite_dir": str(tmp_path),
            "metadata_store": {"dsn": f"sqlite:///{tmp_path / 'memu.db'}"},
        },
    }
    monkeypatch.setattr(migrate_release, "load_config", lambda: config)

    migrate_release.main()

    assert capsys.readouterr().out == "Migrated 0 soul database(s)\n"


def test_release_migration_hides_failed_soul_filename(tmp_path, monkeypatch):
    database = tmp_path / "Private Soul.db"
    monkeypatch.setattr(migrate_release, "load_config", lambda: {
        "llm": {"embedding": {}},
        "storage": {"metadata_store": {"dsn": f"sqlite:///{tmp_path / 'memu.db'}"}},
    })
    monkeypatch.setattr(migrate_release, "soul_databases", lambda _config: [database])
    monkeypatch.setattr(
        migrate_release, "migrate_database",
        lambda *_args: (_ for _ in ()).throw(RuntimeError(str(database))),
    )

    with pytest.raises(RuntimeError) as error:
        migrate_release.main()

    assert str(error.value) == "Soul database migration failed"


@pytest.mark.parametrize("conversations", [False, True])
def test_atomic_span_upgrade_before_import_state(conversations):
    with sqlite3.connect(":memory:") as con:
        con.executescript("""
            CREATE TABLE soul_state(id, last_consolidation_at);
            INSERT INTO soul_state VALUES(1,'2026-05-23T10:00:00+00:00');
            CREATE TABLE resources(user_id, soul_id, local_path, modality, segment_id, created_at, conversation_id);
            INSERT INTO resources VALUES
                ('u','a','2026-05-12.json','conversation','1','2026-05-23 09:10:00','chat:a'),
                ('u','a','2026-05-20.json','conversation','2','2026-05-23 09:20:00','chat:a');
        """)
        if conversations:
            con.executescript("""
                CREATE TABLE conversations(user_id,soul_id,conversation_id,pending_segment_ids);
                INSERT INTO conversations VALUES ('u','a','chat:a','["2"]');
            """)
        migrate_release._seed_atomic_spans(con)
        assert con.execute("SELECT through_day FROM atomic_reflection_spans").fetchall() == (
            [("2026-05-12",)] if conversations else []
        )


def test_atomic_span_upgrade_uses_covered_days_not_save_dates():
    with sqlite3.connect(":memory:") as con:
        con.executescript("""
            CREATE TABLE soul_state(id, last_consolidation_at);
            INSERT INTO soul_state VALUES(1,'2026-05-23T10:00:00+00:00');
            CREATE TABLE conversations(user_id,soul_id,conversation_id,pending_segment_ids,import_state);
            INSERT INTO conversations VALUES
                ('u','a','chat:a','["3"]','{"pending_segment_ids":["4"]}'),
                ('u','a','import:dm:old','[]',NULL),
                ('u','b','chat:b','[]',NULL);
            CREATE TABLE resources(user_id, soul_id, local_path, modality, segment_id, created_at, conversation_id);
            INSERT INTO resources VALUES
                ('u','a','2026-05-01__2026-05-12_2.json','conversation','1','2026-05-23 09:10:00','chat:a'),
                ('u','a','2026-05-24.json','conversation','2','2026-05-24 12:00:00','chat:a'),
                ('u','a','2026-05-20.json','conversation','3','2026-05-23 09:20:00','chat:a'),
                ('u','a','2026-05-21.json','conversation','4','2026-05-23 09:30:00','chat:a'),
                ('u','a','2026-05-22.json','conversation','5','2026-05-23 09:40:00','import:dm:old'),
                ('u','b','2026-05-08.json','conversation','3','2026-05-23 09:10:00','chat:b');
        """)
        migrate_release._seed_atomic_spans(con)
        assert dict(con.execute("SELECT soul_id,through_day FROM atomic_reflection_spans")) == {
            "a": "2026-05-12", "b": "2026-05-08",
        }
        con.execute("UPDATE atomic_reflection_spans SET through_day='2026-05-31'")
        migrate_release._seed_atomic_spans(con)
        assert con.execute("SELECT min(through_day) FROM atomic_reflection_spans").fetchone()[0] == "2026-05-31"


def test_atomic_filing_upgrade_preserves_independent_review():
    with sqlite3.connect(":memory:") as con:
        con.execute("CREATE TABLE category_items(id, reviewed_at)")
        con.execute("INSERT INTO category_items VALUES (1, NULL), (2, '2025-01-01')")
        migrate_release._atomic_filing_review(con)
        assert con.execute("SELECT * FROM category_items ORDER BY id").fetchall() == [
            (1, None, 0), (2, "2025-01-01", 0),
        ]
        con.execute("UPDATE category_items SET atomic_pending=1 WHERE id=2")
        migrate_release._atomic_filing_review(con)
        assert con.execute("SELECT atomic_pending FROM category_items WHERE id=2").fetchone() == (1,)
