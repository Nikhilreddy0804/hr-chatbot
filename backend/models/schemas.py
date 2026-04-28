from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)
    session_id: str = Field(default="default")
    use_rag: bool = True
    history: list[ChatMessage] = Field(default_factory=list)


class SourceDocument(BaseModel):
    content: str
    source: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[SourceDocument] = Field(default_factory=list)
    model_used: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DocumentUpload(BaseModel):
    filename: str
    content: str
    doc_type: str = "policy"


class DocumentResponse(BaseModel):
    message: str
    chunks_added: int
    filename: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    chroma_ready: bool
    document_count: int
