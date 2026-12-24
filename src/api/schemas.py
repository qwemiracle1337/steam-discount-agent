from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    postgres: bool
    qdrant: bool
    qdrant_points: int
    langfuse_enabled: bool


class GameChunkSchema(BaseModel):
    doc_id: str
    steam_appid: int
    title: str
    genres: list[str]
    coop: bool
    base_price_usd: float
    review_summary: str
    score: float
    content: str


class ToolInvocationSchema(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    result_preview: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="default-session", min_length=1, max_length=128)
    user_id: str = Field(default="student", min_length=1, max_length=64)


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    tools_called: list[ToolInvocationSchema]
    retrieved_chunks: list[GameChunkSchema]
    latency_ms: float
    trace_id: str | None = None


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)


class RagSearchResponse(BaseModel):
    query: str
    chunks: list[GameChunkSchema]


class WishlistAddRequest(BaseModel):
    game_title: str = Field(..., min_length=1, max_length=255)
    target_price: float = Field(..., ge=0.0, le=100000.0)
    currency: str = Field(default="RUB", pattern="^(RUB|USD)$")
    user_id: str = Field(default="default", min_length=1, max_length=64)


class WishlistItemSchema(BaseModel):
    id: int
    user_id: str
    game_title: str
    steam_appid: int | None
    target_price: float
    last_checked_price: float | None
    currency: str
    created_at: datetime


class DiscountAlertSchema(BaseModel):
    wishlist_id: int
    game_title: str
    target_price: float
    current_price: float
    currency: str
    discount_percent: int
    message: str


class AlertCheckResponse(BaseModel):
    triggered_count: int
    alerts: list[DiscountAlertSchema]


class NotificationLogSchema(BaseModel):
    id: int
    game_title: str
    target_price: float
    observed_price: float
    currency: str
    discount_percent: int
    message: str
    created_at: str
