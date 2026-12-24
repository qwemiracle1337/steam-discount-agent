from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class GameChunk:
    """Извлеченный чанк из векторной БД Qdrant с оценкой релевантности."""

    doc_id: str
    steam_appid: int
    title: str
    genres: list[str]
    coop: bool
    base_price_usd: float
    review_summary: str
    score: float
    content: str


@dataclass(frozen=True)
class SteamGamePrice:
    """Актуальные данные об игре из публичного Steam Store API."""

    appid: int
    title: str
    current_price: float
    original_price: float
    discount_percent: int
    currency: str
    store_url: str
    short_description: str = ""
    current_price_usd: float | None = None
    original_price_usd: float | None = None


@dataclass(frozen=True)
class DealHistory:
    """История скидок и исторический минимум цены из CheapShark API."""

    title: str
    steam_appid: str | None
    current_best_usd: float
    retail_price_usd: float
    cheapest_ever_usd: float
    cheapest_ever_date: str
    discount_percent: int
    recommendation: str


@dataclass(frozen=True)
class WishlistItem:
    """Запись об отслеживаемой игре в таблице PostgreSQL wishlist_alerts."""

    id: int
    user_id: str
    game_title: str
    steam_appid: int | None
    target_price: float
    last_checked_price: float | None
    currency: str
    created_at: datetime


@dataclass(frozen=True)
class DiscountAlertEvent:
    """Событие срабатывания уведомления о скидке (цена <= target_price)."""

    wishlist_id: int
    game_title: str
    target_price: float
    current_price: float
    currency: str
    discount_percent: int
    message: str


@dataclass
class ToolInvocationLog:
    """Структурированная запись о вызове инструмента агентом."""

    tool_name: str
    arguments: dict[str, Any]
    result_preview: str


@dataclass
class AgentTurnResult:
    """Результат одного хода диалога с агентом для API и UI."""

    thread_id: str
    answer: str
    tools_called: list[ToolInvocationLog] = field(default_factory=list)
    retrieved_chunks: list[GameChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    trace_id: str | None = None
