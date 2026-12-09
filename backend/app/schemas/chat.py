from pydantic import BaseModel, Field
from typing import Literal


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=8000)
    conversation_id: str | None = None


class SourceItem(BaseModel):
    source_id: str
    chunk_id: str
    law_name: str
    categories: str = ""
    unit_label: str = ""
    unit_type: str = ""
    article_number: str = ""
    excerpt: str
    retrieval: dict = Field(default_factory=dict)


class RetrievalInfo(BaseModel):
    strategy: Literal["hybrid", "vector", "bm25", "none"] = "none"
    methods_used: list[Literal["vector", "bm25"]] = Field(default_factory=list)
    vector_chunks: int = 0
    bm25_chunks: int = 0
    overlapping_chunks: int = 0


class ChatResponse(BaseModel):
    conversation_id: str
    status: Literal["answered", "needs_clarification"]
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    retrieval_query: str = ""
    retrieval: RetrievalInfo = Field(default_factory=RetrievalInfo)
