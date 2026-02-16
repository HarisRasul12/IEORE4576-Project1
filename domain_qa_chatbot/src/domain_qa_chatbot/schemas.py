from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None


class Citation(BaseModel):
    chunk_id: str
    score: float
    section: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    citations: list[Citation]
    mode: Literal["in_scope", "oos", "safety"]


class ClearRequest(BaseModel):
    session_id: str


class HealthResponse(BaseModel):
    provider: str
    index_loaded: bool
    mode: str
