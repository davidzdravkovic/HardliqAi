from __future__ import annotations

import logging

from db import connect
from embedding.embedder import embed_text
from embedding.repository import build_chunk_text, fetch_task_for_embed

logger = logging.getLogger(__name__)


def run_embed(topic_id: int) -> None:
    try:
        with connect() as conn:
            task = fetch_task_for_embed(conn, topic_id)
            if task is None:
                logger.info("Skip embed: task topicId=%s not found or not a task", topic_id)
                return

            chunk_text = build_chunk_text(task)
            vector = embed_text(chunk_text)

            conn.execute(
                """
                INSERT INTO "TaskEmbeddings" ("TopicId", "UserId", "ChunkText", "Embedding")
                VALUES (%s, %s, %s, %s)
                ON CONFLICT ("TopicId") DO UPDATE SET
                    "UserId" = EXCLUDED."UserId",
                    "ChunkText" = EXCLUDED."ChunkText",
                    "Embedding" = EXCLUDED."Embedding",
                    "UpdatedAt" = now()
                """,
                (task.topic_id, task.user_id, chunk_text, vector),
            )
            conn.commit()

        logger.info("Embedded topicId=%s userId=%s", topic_id, task.user_id)
    except Exception:
        logger.exception("Embed failed for topicId=%s", topic_id)
