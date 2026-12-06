from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    document_id: int
    k: int = 3


class ChatResponse(BaseModel):
    answer: str