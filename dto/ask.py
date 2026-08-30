from pydantic import BaseModel


class AskRequest(BaseModel):
    userId: int
    question: str


class AskSource(BaseModel):
    topicId: int
    name: str


class AskResponse(BaseModel):
    answer: str
    sources: list[AskSource] = []
