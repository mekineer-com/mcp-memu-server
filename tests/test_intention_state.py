import pytest

from app.services.intention_state import (
    append_memory_cache_entry,
    merge_consolidated_intentions,
    normalize_memory_cache,
    remove_intentions,
    restore_memory_cache_after_undo,
    restore_intentions,
    validate_intention_replacement,
    validate_intentions,
)


def test_validate_intentions_preserves_order_and_duplicate_text():
    assert validate_intentions([
        {"id": "first", "text": " Shared words "},
        {"id": "second", "text": "Shared words"},
    ]) == [
        {"id": "first", "text": "Shared words"},
        {"id": "second", "text": "Shared words"},
    ]


@pytest.mark.parametrize(
    "value",
    [
        None,
        {"items": []},
        ["not-an-object"],
        [{"id": "only-id"}],
        [{"id": "same", "text": "One"}, {"id": "same", "text": "Two"}],
    ],
)
def test_validate_intentions_rejects_noncanonical_state(value):
    with pytest.raises(ValueError):
        validate_intentions(value)


def test_validate_replacement_requires_slug_ids_and_caps_fresh_output():
    with pytest.raises(ValueError, match="Invalid intention id"):
        validate_intention_replacement([{"id": "Not: a slug", "text": "A pursuit"}])
    with pytest.raises(ValueError, match="cannot exceed 5"):
        validate_intention_replacement([
            {"id": f"item-{index}", "text": f"Pursuit {index}"}
            for index in range(6)
        ])


def test_remove_and_restore_intentions_use_exact_positions():
    intentions = [
        {"id": "a", "text": "A"},
        {"id": "b", "text": "B"},
        {"id": "c", "text": "C"},
        {"id": "d", "text": "D"},
    ]
    remaining, removed = remove_intentions(intentions, ["b", "d", "missing"])
    assert remaining == [{"id": "a", "text": "A"}, {"id": "c", "text": "C"}]
    assert removed == [
        {"item": {"id": "b", "text": "B"}, "position": 1},
        {"item": {"id": "d", "text": "D"}, "position": 3},
    ]
    assert restore_intentions(remaining, removed) == intentions


def test_restore_skips_id_already_present_in_replacement():
    current = [{"id": "restored", "text": "Model wording"}]
    removed = [{"item": {"id": "restored", "text": "Old wording"}, "position": 0}]
    assert restore_intentions(current, removed) == current


def test_merge_removes_intention_annulled_while_consolidation_ran():
    snapshot = [{"id": "keep", "text": "Keep"}, {"id": "done", "text": "Done"}]
    current = [{"id": "keep", "text": "Keep"}]
    replacement = [
        {"id": "done", "text": "Done"},
        {"id": "new", "text": "New"},
    ]
    assert merge_consolidated_intentions(snapshot, current, replacement) == [
        {"id": "new", "text": "New"}
    ]


def test_merge_preserves_concurrent_undo_without_duplicate_id():
    snapshot = [{"id": "old", "text": "Old"}]
    current = [
        {"id": "old", "text": "Old"},
        {"id": "restored", "text": "Restored"},
    ]
    replacement = [
        {"id": "fresh", "text": "Fresh"},
        {"id": "restored", "text": "Model wording"},
    ]
    assert merge_consolidated_intentions(snapshot, current, replacement) == replacement


def test_merge_may_temporarily_exceed_cap_only_for_concurrent_restore():
    replacement = [
        {"id": f"item-{index}", "text": f"Pursuit {index}"}
        for index in range(5)
    ]
    current = [{"id": "restored", "text": "Restored"}]
    merged = merge_consolidated_intentions([], current, replacement)
    assert len(merged) == 6
    assert merged[0] == {"id": "restored", "text": "Restored"}


def test_normalize_memory_cache_caps_size_and_entry_length():
    cache = normalize_memory_cache(["x" * 700 for _ in range(12)])
    assert len(cache) == 7
    assert all(len(entry) == 600 for entry in cache)


def test_cache_undo_preserves_later_entries_without_restoring_evictions():
    after_turn = ["b", "c", "d", "e", "f", "g", "turn"]
    after_wake = ["c", "d", "e", "f", "g", "turn", "wake"]

    assert restore_memory_cache_after_undo(after_wake, "turn") == [
        "c", "d", "e", "f", "g", "wake"
    ]
    assert restore_memory_cache_after_undo(after_turn, "turn") == ["b", "c", "d", "e", "f", "g"]


@pytest.mark.parametrize("before", [[], ["p", "q"], ["p", "p"]])
@pytest.mark.parametrize("undo_order", [("A", "B"), ("B", "A")])
@pytest.mark.parametrize("later", [[], ["wake"]])
def test_cache_undos_compose_without_replaying_stale_snapshots(before, undo_order, later):
    current = append_memory_cache_entry(append_memory_cache_entry(before, "A"), "B") + later
    remaining = ["A", "B"]

    for entry in undo_order:
        current = restore_memory_cache_after_undo(current, entry)
        remaining.remove(entry)
        assert current == before + remaining + later


@pytest.mark.parametrize("undo_order", [("A", "B"), ("B", "A")])
def test_cache_undos_do_not_guess_evicted_history_after_another_undo(undo_order):
    before = ["a", "b", "c", "d", "e", "f", "g"]
    current = append_memory_cache_entry(append_memory_cache_entry(before, "A"), "B")

    first, second = undo_order
    current = restore_memory_cache_after_undo(current, first)
    assert current == before[2:] + [second]
    current = restore_memory_cache_after_undo(current, second)
    assert current == before[2:]


@pytest.mark.parametrize("current,entry,expected", [
    (["turn", "later"], "turn", ["later"]),
    (["later", "later"], "turn", ["later", "later"]),
    (["before", "later"], None, ["before", "later"]),
    (["before", "later"], " ", ["before", "later"]),
    (["p", "turn", "wake", "turn"], "turn", ["p", "turn", "wake", "turn"]),
    (["turn", "turn"], "turn", ["turn", "turn"]),
    (["p", "p", "turn", "wake", "wake"], "turn", ["p", "p", "wake", "wake"]),
    (["q", "turn", "1", "2", "3", "4", "5"], "turn", ["q", "1", "2", "3", "4", "5"]),
])
def test_cache_undo_preserves_absent_and_ambiguous_thoughts(current, entry, expected):
    assert restore_memory_cache_after_undo(current, entry) == expected


@pytest.mark.parametrize("before", [
    ["a", "b"],
    ["a", "b", "c", "d", "e", "f", "g"],
    ["a", "a", "b", "c", "d", "e", "f"],
])
@pytest.mark.parametrize("later_count", range(8))
def test_cache_undo_matches_capped_append_history(before, later_count):
    current = append_memory_cache_entry(before, "turn")
    for index in range(later_count):
        entry = f"wake-{index}"
        current = append_memory_cache_entry(current, entry)

    assert restore_memory_cache_after_undo(current, "turn") == [item for item in current if item != "turn"]
