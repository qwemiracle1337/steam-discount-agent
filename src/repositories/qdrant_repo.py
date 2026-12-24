from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.domain.models import GameChunk


class QdrantGameRepository:
    """Репозиторий векторной базы данных Qdrant для хранения и поиска карточек игр."""

    def __init__(self, url: str, collection_name: str):
        self._url = url
        self._collection = collection_name
        self._client = QdrantClient(url=url, timeout=15.0, check_compatibility=False)

    def ping(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return int(self._client.count(collection_name=self._collection, exact=True).count)

    def recreate_collection(self, vector_size: int) -> None:
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(collection_name=self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Коллекция Qdrant '{self._collection}' пересоздана (dim={vector_size}, cosine).")

    def upsert_points(self, points: list[tuple[int, list[float], dict[str, Any]]]) -> int:
        structs = [PointStruct(id=pid, vector=vec, payload=payload) for pid, vec, payload in points]
        self._client.upsert(collection_name=self._collection, points=structs, wait=True)
        return len(structs)

    def search(self, query_vector: list[float], top_k: int = 3) -> list[GameChunk]:
        if not self._client.collection_exists(self._collection):
            logger.warning(f"Коллекция Qdrant '{self._collection}' не найдена.")
            return []

        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        chunks: list[GameChunk] = []
        for pt in response.points:
            p = pt.payload or {}
            chunks.append(
                GameChunk(
                    doc_id=str(p.get("doc_id", "")),
                    steam_appid=int(p.get("steam_appid", 0)),
                    title=str(p.get("title", "")),
                    genres=list(p.get("genres", [])),
                    coop=bool(p.get("coop", False)),
                    base_price_usd=float(p.get("base_price_usd", 0.0)),
                    review_summary=str(p.get("review_summary", "")),
                    score=round(float(pt.score), 4),
                    content=str(p.get("content", "")),
                )
            )
        return chunks
