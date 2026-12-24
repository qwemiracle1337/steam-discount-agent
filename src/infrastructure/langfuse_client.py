import os
from typing import Any

from loguru import logger

from src.config import Settings


def get_langfuse_client(settings: Settings):
    """Возвращает клиент Langfuse Cloud, если ключи настроены."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.warning("Ключи Langfuse не заданы - трейсинг Langfuse отключен.")
        return None
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host

    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def create_langfuse_callback(settings: Settings, session_id: str, user_id: str = "demo-user") -> Any:
    """Создает LangChain CallbackHandler для автоматического трейсинга LangGraph в Langfuse."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host

    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler()
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler
            return CallbackHandler(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                session_id=session_id,
                user_id=user_id,
            )
        except Exception as exc:
            logger.warning(f"Не удалось инициализировать Langfuse CallbackHandler: {exc}")
            return None


def flush_langfuse(settings: Settings) -> None:
    """Принудительно отправляет накопленные трейсы и события в Langfuse Cloud."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return
    try:
        from langfuse import get_client

        get_client().flush()
        logger.info("Трейсы Langfuse успешно отправлены (flushed).")
    except Exception as exc:
        logger.warning(f"Не удалось выполнить flush Langfuse: {exc}")

