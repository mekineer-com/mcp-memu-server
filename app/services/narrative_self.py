from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from memu.database.models import Triple

if TYPE_CHECKING:
    from memu.app import MemoryService


def snapshot_previous_narrative_self(
    svc: MemoryService,
    *,
    scope: dict[str, str],
    old_text: str,
    old_embedding: list[float],
    session: Any | None = None,
) -> str:
    prev_snapshots = svc.database.memory_item_repo.list_items(
        {"memory_type": "narrative_self", **scope}, include_embeddings=False, session=session,
    )
    previous = max(
        prev_snapshots.values(),
        key=lambda row: (row.created_at, row.memory_ref or 0, row.id),
        default=None,
    )
    item = svc.database.memory_item_repo.create_item(
        resource_id=None,
        memory_type="narrative_self",
        summary=old_text,
        embedding=old_embedding,
        user_data=scope,
        source_role="soul",
        happened_at=datetime.now(UTC),
        session=session,
    )
    new_id = str(item.id)
    if previous is not None:
        svc.database.triple_repo.add(
            Triple(
                subject_id=previous.id,
                subject_kind="memory",
                predicate="evolved_into",
                object_id=new_id,
                object_kind="memory",
                source_memory_id=new_id,
            ),
            user_data=scope,
            session=session,
        )
    return new_id
