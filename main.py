from contextlib import asynccontextmanager
import logging
import os

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException

from config import settings
from embedding.service import run_embed
from rag.ask_service import (
    ASSISTANT_UNAVAILABLE_MESSAGE,
    AskServiceUnavailableError,
    RAG_SERVICE_UNAVAILABLE_CODE,
    prepare_ask,
)
from dto.ask import AskRequest, AskResponse, AskSource
from dto.embed import EmbedAcceptedResponse, EmbedRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _internal_key() -> str | None:
    value = os.getenv("RAG_INTERNAL_KEY")
    return value if value else None


def _require_internal_key(x_internal_key: str | None) -> None:
    expected = _internal_key()
    if expected and x_internal_key != expected:
        raise HTTPException(status_code=401, detail="Invalid internal key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower() or "ollama"
    if provider == "ollama":
        logger.info(
            "LLM provider: ollama model=%s baseUrl=%s",
            os.getenv("OLLAMA_MODEL", "gpt-oss:120b-cloud"),
            os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        )
    else:
        logger.info(
            "LLM provider: gemini model=%s",
            os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/internal/embed", status_code=202, response_model=EmbedAcceptedResponse)
async def embed(
    request: EmbedRequest,
    background_tasks: BackgroundTasks,
    x_internal_key: str | None = Header(default=None),
) -> EmbedAcceptedResponse:
    _require_internal_key(x_internal_key)
    background_tasks.add_task(run_embed, request.topicId)
    return EmbedAcceptedResponse(topicId=request.topicId)


@app.post("/internal/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    x_internal_key: str | None = Header(default=None),
) -> AskResponse:
    _require_internal_key(x_internal_key)
    try:
        prepared = prepare_ask(request.userId, request.question)
    except AskServiceUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={
                "errorCode": RAG_SERVICE_UNAVAILABLE_CODE,
                "message": ASSISTANT_UNAVAILABLE_MESSAGE,
            },
        ) from None
    logger.info(
        "Ask retrieval userId=%s chunks=%s contextChars=%s",
        request.userId,
        len(prepared.chunks),
        len(prepared.context),
    )
    return AskResponse(
        answer=prepared.answer,
        sources=[
            AskSource(topicId=source.topic_id, name=source.name)
            for source in prepared.sources
        ],
    )
