from dataclasses import dataclass

from fastapi import Request

from src.config import Settings, get_settings
from src.infrastructure.checkpointer import PostgresCheckpointerManager
from src.infrastructure.langfuse_client import flush_langfuse
from src.infrastructure.logging import configure_logging
from src.repositories.postgres_repo import PostgresWishlistRepository
from src.repositories.qdrant_repo import QdrantGameRepository
from src.services.agent_service import SteamAgentService
from src.services.cheapshark_client import CheapSharkClient
from src.services.rag_service import RagService
from src.services.steam_client import SteamStoreClient
from src.services.wishlist_service import WishlistService


@dataclass
class ServiceContainer:
    """Контейнер зависимостей слоистой архитектуры (Presentation -> Services -> Repositories)."""

    settings: Settings
    postgres_repo: PostgresWishlistRepository
    qdrant_repo: QdrantGameRepository
    checkpointer_mgr: PostgresCheckpointerManager
    steam_client: SteamStoreClient
    cheapshark_client: CheapSharkClient
    rag_service: RagService
    wishlist_service: WishlistService
    agent_service: SteamAgentService | None = None

    def get_agent(self) -> SteamAgentService:
        if self.agent_service is None:
            self.agent_service = SteamAgentService(
                settings=self.settings,
                checkpointer_mgr=self.checkpointer_mgr,
                rag_service=self.rag_service,
                steam_client=self.steam_client,
                cheapshark_client=self.cheapshark_client,
                wishlist_service=self.wishlist_service,
            )
        return self.agent_service

    def startup(self) -> None:
        configure_logging()
        self.postgres_repo.init_schema()
        self.checkpointer_mgr.start()

    def shutdown(self) -> None:
        flush_langfuse(self.settings)
        self.checkpointer_mgr.close()


def build_container(settings: Settings | None = None) -> ServiceContainer:
    cfg = settings or get_settings()
    postgres_repo = PostgresWishlistRepository(cfg.postgres_dsn)
    qdrant_repo = QdrantGameRepository(cfg.qdrant_url, cfg.qdrant_collection)
    checkpointer_mgr = PostgresCheckpointerManager(cfg.postgres_dsn)
    steam_client = SteamStoreClient()
    cheapshark_client = CheapSharkClient()
    rag_service = RagService(
        qdrant_repo=qdrant_repo,
        embedding_model_name=cfg.embedding_model,
        reranker_model_name=cfg.reranker_model,
        use_reranker=cfg.use_reranker,
    )
    wishlist_service = WishlistService(
        repo=postgres_repo,
        steam_client=steam_client,
        cheapshark_client=cheapshark_client,
    )
    return ServiceContainer(
        settings=cfg,
        postgres_repo=postgres_repo,
        qdrant_repo=qdrant_repo,
        checkpointer_mgr=checkpointer_mgr,
        steam_client=steam_client,
        cheapshark_client=cheapshark_client,
        rag_service=rag_service,
        wishlist_service=wishlist_service,
    )


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


def get_rag_service(request: Request) -> RagService:
    return get_container(request).rag_service


def get_wishlist_service(request: Request) -> WishlistService:
    return get_container(request).wishlist_service


def get_agent_service(request: Request) -> SteamAgentService:
    return get_container(request).get_agent()
