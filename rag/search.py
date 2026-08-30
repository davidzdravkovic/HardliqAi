from __future__ import annotations

import os
import re
from dataclasses import dataclass

import psycopg
from pgvector import Vector

from embedding.embedder import embed_text

TOP_K = int(os.getenv("RAG_TOP_K", "8"))
BROAD_LIMIT = int(os.getenv("RAG_BROAD_LIMIT", "50"))

_BROAD_PATTERN = re.compile(
    r"\b(summarize|summary|overview|everything|all my|list all|what do i have)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    topic_id: int
    name: str
    chunk_text: str
    distance: float | None = None


def is_broad_query(question: str) -> bool:
    return bool(_BROAD_PATTERN.search(question))


def search_similar(
    conn: psycopg.Connection,
    user_id: int,
    question: str,
) -> list[RetrievedChunk]:
    if is_broad_query(question):
        return _fetch_many(conn, user_id, BROAD_LIMIT)

    query_vector = Vector(embed_text(question))
    rows = conn.execute(
        """
        SELECT te."TopicId", t."Name", te."ChunkText", te."Embedding" <=> %s::vector AS distance
        FROM "TaskEmbeddings" te
        INNER JOIN "Topics" t ON t."Id" = te."TopicId"
        WHERE te."UserId" = %s
        ORDER BY distance
        LIMIT %s
        """,
        (query_vector, user_id, TOP_K),
    ).fetchall()

    return [
        RetrievedChunk(
            topic_id=row[0],
            name=row[1],
            chunk_text=row[2],
            distance=float(row[3]),
        )
        for row in rows
    ]


def _fetch_many(conn: psycopg.Connection, user_id: int, limit: int) -> list[RetrievedChunk]:
    rows = conn.execute(
        """
        SELECT te."TopicId", t."Name", te."ChunkText"
        FROM "TaskEmbeddings" te
        INNER JOIN "Topics" t ON t."Id" = te."TopicId"
        WHERE te."UserId" = %s
        ORDER BY te."UpdatedAt" DESC
        LIMIT %s
        """,
        (user_id, limit),
    ).fetchall()

    return [
        RetrievedChunk(topic_id=row[0], name=row[1], chunk_text=row[2])
        for row in rows
    ]
