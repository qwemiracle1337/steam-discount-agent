import json
import math
from pathlib import Path
from typing import Any

from loguru import logger
from sentence_transformers import SentenceTransformer

from src.domain.models import GameChunk
from src.repositories.qdrant_repo import QdrantGameRepository


def compute_retrieval_metrics(
    ranked_doc_ids: list[str],
    relevant_doc_ids: list[str],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Чистая функция расчета метрик качества векторного поиска: Hit@k, Recall@k, MRR@5, NDCG@5."""
    rel_set = set(relevant_doc_ids)
    metrics: dict[str, float] = {}

    for k in k_values:
        top_k = ranked_doc_ids[:k]
        hits = sum(1 for d in top_k if d in rel_set)
        metrics[f"hit@{k}"] = 1.0 if hits > 0 else 0.0
        metrics[f"recall@{k}"] = hits / max(1, len(rel_set))

    # MRR@5
    rr = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:5], start=1):
        if doc_id in rel_set:
            rr = 1.0 / rank
            break
    metrics["mrr@5"] = rr

    # NDCG@5
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:5], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel_set), 5) + 1))
    metrics["ndcg@5"] = dcg / idcg if idcg > 0 else 0.0
    return metrics


class RagService:
    """Сервис индексации, векторного поиска в Qdrant, логирования чанков и оценки качества."""

    def __init__(self, qdrant_repo: QdrantGameRepository, embedding_model_name: str):
        self._repo = qdrant_repo
        self._model_name = embedding_model_name
        self._use_e5_prefix = "e5" in embedding_model_name.lower()
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(f"Загрузка модели эмбеддингов: {self._model_name}")
            self._embedder = SentenceTransformer(self._model_name)
        return self._embedder

    def index_games_file(self, kb_path: Path) -> int:
        records = json.loads(kb_path.read_text(encoding="utf-8"))
        texts = []
        for rec in records:
            genres_str = ", ".join(rec.get("genres", []))
            coop_str = "есть кооператив/мультиплеер" if rec.get("coop") else "одиночная игра"
            full_text = (
                f"{rec['title']} ({rec.get('release_year', '')}). "
                f"Жанры: {genres_str}. Режим: {coop_str}. "
                f"Отзывы: {rec.get('review_summary', '')}. "
                f"{rec['content']}"
            )
            texts.append(f"passage: {full_text}" if self._use_e5_prefix else full_text)

        vectors = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        dim = len(vectors[0])
        self._repo.recreate_collection(vector_size=dim)

        points = []
        for idx, (rec, vec) in enumerate(zip(records, vectors), start=1):
            payload = {
                "doc_id": rec["doc_id"],
                "steam_appid": rec["steam_appid"],
                "title": rec["title"],
                "genres": rec.get("genres", []),
                "coop": rec.get("coop", False),
                "base_price_usd": rec.get("base_price_usd", 0.0),
                "review_summary": rec.get("review_summary", ""),
                "content": rec["content"],
            }
            points.append((idx, vec, payload))

        n_upserted = self._repo.upsert_points(points)
        logger.info(f"В Qdrant проиндексировано {n_upserted} карточек игр из {kb_path.name}.")
        return n_upserted

    def search_games(self, query: str, top_k: int = 3) -> list[GameChunk]:
        q_in = f"query: {query}" if self._use_e5_prefix else query
        q_vec = self.embedder.encode([q_in], normalize_embeddings=True)[0].tolist()
        chunks = self._repo.search(q_vec, top_k=top_k)

        # Явное структурированное логирование извлеченных чанков (обязательное требование ТЗ)
        logger.info(f"[RAG / Qdrant] Запрос: '{query}' -> извлечено {len(chunks)} чанков:")
        for rank, ch in enumerate(chunks, start=1):
            logger.info(
                f"  [chunk #{rank}] doc_id={ch.doc_id} | title='{ch.title}' | "
                f"score={ch.score:.4f} | preview='{ch.content[:95]}...'"
            )
        return chunks

    def evaluate_dataset(self, eval_path: Path, top_k: int = 5) -> dict[str, Any]:
        eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
        per_query = []
        for item in eval_items:
            chunks = self.search_games(item["query"], top_k=top_k)
            ranked_ids = [c.doc_id for c in chunks]
            m = compute_retrieval_metrics(ranked_ids, item["relevant_doc_ids"])
            per_query.append({
                "query": item["query"],
                "relevant_doc_ids": item["relevant_doc_ids"],
                "ground_truth": item["ground_truth"],
                "retrieved_doc_ids": ranked_ids,
                "top1_title": chunks[0].title if chunks else "",
                "top1_score": chunks[0].score if chunks else 0.0,
                "retrieved_contexts": [f"{c.title}: {c.content}" for c in chunks[:3]],
                **m,
            })

        keys = ["hit@1", "hit@3", "recall@3", "mrr@5", "ndcg@5"]
        summary = {k: round(sum(r[k] for r in per_query) / max(1, len(per_query)), 4) for k in keys}
        return {"summary": summary, "items": per_query}
