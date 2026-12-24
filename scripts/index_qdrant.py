import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger

from src.config import get_settings
from src.infrastructure.logging import configure_logging
from src.repositories.qdrant_repo import QdrantGameRepository
from src.services.rag_service import RagService


def main() -> None:
    configure_logging()
    settings = get_settings()
    kb_path = PROJECT_ROOT / "data" / "games_kb.json"

    repo = QdrantGameRepository(settings.qdrant_url, settings.qdrant_collection)
    if not repo.ping():
        raise RuntimeError(
            f"Qdrant недоступен по адресу {settings.qdrant_url}. "
            "Запустите инфраструктуру командой: docker compose up -d"
        )

    rag = RagService(qdrant_repo=repo, embedding_model_name=settings.embedding_model)
    n_indexed = rag.index_games_file(kb_path)
    total = repo.count()
    logger.info(f"Индексация завершена: загружено {n_indexed}, всего точек в коллекции '{settings.qdrant_collection}': {total}")


if __name__ == "__main__":
    main()
