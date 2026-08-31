from __future__ import annotations

import logging
import os
import re

from db import connect
from rag.llm import LlmError, LlmNotConfiguredError, generate_answer
from rag.search import RetrievedChunk, search_similar

logger = logging.getLogger(__name__)

RAG_SERVICE_UNAVAILABLE_CODE = "rag-service-unavailable"
ASSISTANT_UNAVAILABLE_MESSAGE = (
    "I couldn't reach the assistant right now. Please try again in a moment."
)

_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.42"))

_NO_CONTEXT_PATTERN = re.compile(
    r"\b("
    r"unrelated to your (?:tasks|work)|"
    r"not related to your (?:tasks|work)|"
    r"outside (?:your tasks|your work|what i can help)|"
    r"does not contain (?:information|anything)|"
    r"can't help with (?:that|this)|"
    r"cannot help with (?:that|this)"
    r")\b",
    re.IGNORECASE,
)

class AskServiceUnavailableError(Exception):
    """LLM or assistant configuration failed; mapped to HTTP 503 at the API edge."""


class AskSource:
    __slots__ = ("topic_id", "name")

    def __init__(self, topic_id: int, name: str) -> None:
        self.topic_id = topic_id
        self.name = name


class PreparedAsk:
    __slots__ = ("answer", "sources", "context", "chunks")

    def __init__(
        self,
        answer: str,
        sources: list[AskSource],
        context: str,
        chunks: list[RetrievedChunk],
    ) -> None:
        self.answer = answer
        self.sources = sources
        self.context = context
        self.chunks = chunks


def _answer_uses_context(answer: str) -> bool:
    return not _NO_CONTEXT_PATTERN.search(answer)


def _filter_sources(
    chunks: list[RetrievedChunk],
    sources: list[AskSource],
    answer: str,
) -> list[AskSource]:
    if not sources or not _answer_uses_context(answer):
        return []

    best = chunks[0].distance if chunks else None
    if best is not None and best > _MAX_DISTANCE:
        return []

    return [
        source
        for source, chunk in zip(sources, chunks, strict=True)
        if chunk.distance is None or chunk.distance <= _MAX_DISTANCE
    ]


def prepare_ask(user_id: int, question: str) -> PreparedAsk:
    with connect() as conn:
        chunks = search_similar(conn, user_id, question)

    sources = [AskSource(topic_id=chunk.topic_id, name=chunk.name) for chunk in chunks]

    if not chunks:
        return PreparedAsk(
            answer=(
                "I don't have any of your tasks to work with yet. "
                "Add a few tasks and ask me again — I'm happy to help once you're set up."
            ),
            sources=[],
            context="",
            chunks=[],
        )

    context_blocks = [
        f"[{index + 1}] (topicId={chunk.topic_id})\n{chunk.chunk_text}"
        for index, chunk in enumerate(chunks)
    ]
    context = "\n\n".join(context_blocks)

    try:
        answer = generate_answer(question, context)
    except LlmNotConfiguredError as exc:
        logger.warning("LLM not configured: %s", exc)
        raise AskServiceUnavailableError from exc
    except LlmError as exc:
        logger.warning("LLM error: %s", exc)
        raise AskServiceUnavailableError from exc

    sources = _filter_sources(chunks, sources, answer)

    return PreparedAsk(
        answer=answer,
        sources=sources,
        context=context,
        chunks=chunks,
    )
