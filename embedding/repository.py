from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg

STATUS_NAMES = {
    0: "Pending",
    1: "Completed",
    2: "Canceled",
}


@dataclass(frozen=True)
class TaskForEmbed:
    topic_id: int
    user_id: int
    name: str
    folder_path: str
    description: str
    status: str
    created_at: datetime


def _folder_path(conn: psycopg.Connection, user_id: int, parent_id: int | None) -> str:
    parts: list[str] = []
    current = parent_id

    while current is not None:
        row = conn.execute(
            """
            SELECT "Name", "ParentId", "Type"
            FROM "Topics"
            WHERE "Id" = %s AND "UserId" = %s
            """,
            (current, user_id),
        ).fetchone()

        if row is None:
            break

        name, next_parent_id, topic_type = row
        if topic_type == "topic":
            parts.append(name)
        current = next_parent_id

    parts.reverse()
    return " / ".join(parts) if parts else "Root"


def fetch_task_for_embed(conn: psycopg.Connection, topic_id: int) -> TaskForEmbed | None:
    row = conn.execute(
        """
        SELECT
            t."Id",
            t."UserId",
            t."Name",
            t."ParentId",
            t."Type",
            ti."Description",
            ti."Status",
            ti."CreatedAt"
        FROM "Topics" t
        INNER JOIN "TaskItems" ti ON ti."TopicId" = t."Id"
        WHERE t."Id" = %s
        """,
        (topic_id,),
    ).fetchone()

    if row is None:
        return None

    topic_id_value, user_id, name, parent_id, topic_type, description, status, created_at = row
    if topic_type != "task":
        return None

    parent_names = _folder_path(conn, user_id, parent_id)
    status_name = STATUS_NAMES.get(status, str(status))

    return TaskForEmbed(
        topic_id=topic_id_value,
        user_id=user_id,
        name=name,
        folder_path=parent_names,
        description=description,
        status=status_name,
        created_at=created_at,
    )


def build_chunk_text(task: TaskForEmbed) -> str:
    created = task.created_at.isoformat()
    return (
        f"Task: {task.name}\n"
        f"Folder: {task.folder_path}\n"
        f"Status: {task.status}\n"
        f"Description: {task.description}\n"
        f"Created: {created}"
    )
