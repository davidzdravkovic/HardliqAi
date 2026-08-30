from pydantic import BaseModel


class EmbedRequest(BaseModel):
    topicId: int


class EmbedAcceptedResponse(BaseModel):
    accepted: bool = True
    topicId: int
