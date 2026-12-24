from datetime import UTC, datetime
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Settings
from src.domain.models import (
    AgentTurnResult,
    DiscountAlertEvent,
    GameChunk,
    ToolInvocationLog,
    WishlistItem,
)


class StubPostgresRepo:
    def ping(self) -> bool:
        return True

    def init_schema(self) -> None:
        pass


class StubQdrantRepo:
    def ping(self) -> bool:
        return True

    def count(self) -> int:
        return 24


class StubCheckpointer:
    def start(self):
        return None

    def close(self):
        pass


class StubRagService:
    def search_games(
        self,
        query: str,
        top_k: int = 3,
        min_score: float | None = None,
    ) -> list[GameChunk]:
        chunks = [
            GameChunk(
                doc_id="hades",
                steam_appid=1145360,
                title="Hades",
                genres=["Roguelike", "Action"],
                coop=False,
                base_price_usd=24.99,
                review_summary="Overwhelmingly Positive (98%)",
                score=0.9123,
                content="Динамичный изометрический рогалик по древнегреческой мифологии.",
            )
        ]
        if min_score is not None:
            chunks = [c for c in chunks if c.score >= min_score]
        return chunks[:top_k]


class StubWishlistService:
    def __init__(self):
        self._items = [
            WishlistItem(
                id=1,
                user_id="default",
                game_title="Hades",
                steam_appid=1145360,
                target_price=400.0,
                last_checked_price=220.0,
                currency="RUB",
                created_at=datetime.now(UTC),
            )
        ]

    def list_games(self, user_id: str = "default"):
        return self._items

    def add_game(
        self,
        game_title: str,
        target_price: float,
        currency: str = "RUB",
        user_id: str = "default",
    ):
        item = WishlistItem(
            id=2,
            user_id=user_id,
            game_title=game_title,
            steam_appid=1245620,
            target_price=target_price,
            last_checked_price=703.0,
            currency=currency,
            created_at=datetime.now(UTC),
        )
        self._items.append(item)
        return item

    def remove_game(self, game_title: str, user_id: str = "default") -> bool:
        return game_title.lower() == "hades"

    def check_alerts(self, user_id: str = "default"):
        return [
            DiscountAlertEvent(
                wishlist_id=1,
                game_title="Hades",
                target_price=400.0,
                current_price=220.0,
                currency="RUB",
                discount_percent=75,
                message="Цена на «Hades» снизилась до 220 ₽ (скидка -75%).",
            )
        ]

    def list_notifications(self, limit: int = 20):
        return []


class StubAgentService:
    def chat(self, message: str, thread_id: str = "default", user_id: str = "student") -> AgentTurnResult:
        return AgentTurnResult(
            thread_id=thread_id,
            answer="Рекомендую Hades из базы знаний Qdrant.",
            tools_called=[
                ToolInvocationLog(
                    tool_name="search_games_kb",
                    arguments={"query": message, "top_k": 3},
                    result_preview='[{"doc_id": "hades", "title": "Hades"}]',
                )
            ],
            retrieved_chunks=StubRagService().search_games(message, top_k=1),
            latency_ms=123.4,
            trace_id="test-trace-id",
        )


def _make_test_client() -> TestClient:
    rag = StubRagService()
    wl = StubWishlistService()
    agent = StubAgentService()
    container = SimpleNamespace(
        settings=Settings(langfuse_public_key="", langfuse_secret_key=""),
        postgres_repo=StubPostgresRepo(),
        qdrant_repo=StubQdrantRepo(),
        checkpointer_mgr=StubCheckpointer(),
        rag_service=rag,
        wishlist_service=wl,
        get_agent=lambda: agent,
        startup=lambda: None,
        shutdown=lambda: None,
    )
    app = create_app(container=container, init_infra=False)
    return TestClient(app)


def test_health_endpoint():
    client = _make_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["qdrant_points"] == 24


def test_rag_search_endpoint():
    client = _make_test_client()
    resp = client.post("/rag/search", json={"query": "рогалик", "top_k": 3, "min_score": 0.15})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["chunks"]) == 1
    assert body["chunks"][0]["doc_id"] == "hades"


def test_wishlist_endpoints():
    client = _make_test_client()
    assert len(client.get("/wishlist").json()) == 1

    created = client.post(
        "/wishlist",
        json={"game_title": "Project Zomboid", "target_price": 800.0, "currency": "RUB"},
    )
    assert created.status_code == 201
    assert created.json()["game_title"] == "Project Zomboid"
    assert created.json()["currency"] == "RUB"

    alerts = client.post("/wishlist/check-alerts")
    assert alerts.status_code == 200
    assert alerts.json()["triggered_count"] == 1


def test_chat_endpoint():
    client = _make_test_client()
    resp = client.post("/chat", json={"message": "Посоветуй рогалик", "thread_id": "t1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["thread_id"] == "t1"
    assert body["tools_called"][0]["tool_name"] == "search_games_kb"
    assert body["retrieved_chunks"][0]["doc_id"] == "hades"
