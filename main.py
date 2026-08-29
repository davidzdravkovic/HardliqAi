from contextlib import asynccontextmanager
import os

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from pydantic import BaseModel

from config import settings


def _internal_key() -> str | None:
    value = os.getenv("RAG_INTERNAL_KEY")
    return value if value else None


def _require_internal_key(x_internal_key: str | None) -> None:
    expected = _internal_key()
    if expected and x_internal_key != expected:
        raise HTTPException(status_code=401, detail="Invalid internal key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    print(
        f"Database config: {settings.username}@{settings.host}:{settings.port}/{settings.database}"
    )
    yield


app = FastAPI(lifespan=lifespan)


class EmbedRequest(BaseModel):
    topicId: int


class EmbedAcceptedResponse(BaseModel):
    accepted: bool = True
    topicId: int


class AskRequest(BaseModel):
    userId: int
    question: str


class AskSource(BaseModel):
    topicId: int
    name: str


class AskResponse(BaseModel):
    answer: str
    sources: list[AskSource] = []


def run_embed(topic_id: int) -> None:
    print(f"RAG embed queued for topicId={topic_id}")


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
async def ask(
    request: AskRequest,
    x_internal_key: str | None = Header(default=None),
) -> AskResponse:
    _require_internal_key(x_internal_key)
    return AskResponse(answer="I am here")
