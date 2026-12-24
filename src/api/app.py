from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.dependencies import ServiceContainer, build_container
from src.api.routers import chat, health, rag, wishlist


def create_app(container: ServiceContainer | None = None, init_infra: bool = True) -> FastAPI:
    """Фабрика FastAPI-приложения с четким разделением слоев и DI."""
    app_container = container or build_container()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = app_container
        if init_infra:
            app_container.startup()
        try:
            yield
        finally:
            if init_infra:
                app_container.shutdown()

    app = FastAPI(
        title="Steam Discount Agent API",
        version="0.1.0",
        description=(
            "REST API для AI-агента подбора игр Steam: LangGraph + 4 инструмента, "
            "векторный поиск Qdrant, память диалога PostgreSQL и трейсинг Langfuse."
        ),
        lifespan=lifespan,
    )
    app.state.container = app_container
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(rag.router)
    app.include_router(wishlist.router)
    return app


app = create_app()
