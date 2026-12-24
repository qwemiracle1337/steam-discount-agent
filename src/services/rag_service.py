import json
import math
from pathlib import Path
from typing import Any

from loguru import logger
from sentence_transformers import CrossEncoder, SentenceTransformer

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


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class RagService:
    """Сервис индексации, векторного поиска Qdrant, Cross-Encoder реранкинга и оценки качества."""

    def __init__(
        self,
        qdrant_repo: QdrantGameRepository,
        embedding_model_name: str,
        reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        use_reranker: bool = True,
    ):
        self._repo = qdrant_repo
        self._model_name = embedding_model_name
        self._reranker_name = reranker_model_name
        self._use_reranker = use_reranker
        self._use_e5_prefix = "e5" in embedding_model_name.lower()
        self._embedder: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(f"Загрузка модели эмбеддингов: {self._model_name}")
            self._embedder = SentenceTransformer(self._model_name)
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info(f"Загрузка Cross-Encoder реранкера: {self._reranker_name}")
            self._reranker = CrossEncoder(self._reranker_name)
        return self._reranker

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

    def search_games(
        self,
        query: str,
        top_k: int = 3,
        use_reranker: bool | None = None,
        min_score: float | None = None,
    ) -> list[GameChunk]:
        apply_rerank = self._use_reranker if use_reranker is None else use_reranker
        candidate_k = max(top_k * 3, 12) if apply_rerank else top_k

        q_in = f"query: {query}" if self._use_e5_prefix else query
        q_vec = self.embedder.encode([q_in], normalize_embeddings=True)[0].tolist()
        candidates = self._repo.search(q_vec, top_k=candidate_k)

        if apply_rerank and len(candidates) > 1:
            pairs = [
                (query, f"{c.title}. Жанры: {', '.join(c.genres)}. {c.content}")
                for c in candidates
            ]
            logits = self.reranker.predict(pairs)
            scored = sorted(
                zip(candidates, logits),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            reranked = [
                GameChunk(
                    doc_id=ch.doc_id,
                    steam_appid=ch.steam_appid,
                    title=ch.title,
                    genres=ch.genres,
                    coop=ch.coop,
                    base_price_usd=ch.base_price_usd,
                    review_summary=ch.review_summary,
                    score=round(_sigmoid(float(logit)), 4),
                    content=ch.content,
                )
                for ch, logit in scored
            ]
            if min_score is not None:
                reranked = [ch for ch in reranked if ch.score >= min_score]
            chunks = reranked[:top_k]
            mode_label = "Qdrant + Cross-Encoder"
        else:
            chunks = candidates[:top_k]
            if min_score is not None:
                chunks = [ch for ch in chunks if ch.score >= min_score]
            mode_label = "Qdrant Dense"

        # Явное структурированное логирование извлеченных чанков (обязательное требование ТЗ)
        logger.info(f"[RAG / {mode_label}] Запрос: '{query}' -> извлечено {len(chunks)} чанков:")
        for rank, ch in enumerate(chunks, start=1):
            logger.info(
                f"  [chunk #{rank}] doc_id={ch.doc_id} | title='{ch.title}' | "
                f"score={ch.score:.4f} | preview='{ch.content[:95]}...'"
            )
        return chunks

    def evaluate_dataset(
        self,
        eval_path: Path,
        top_k: int = 5,
        use_reranker: bool | None = None,
    ) -> dict[str, Any]:
        eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
        per_query = []
        for item in eval_items:
            chunks = self.search_games(item["query"], top_k=top_k, use_reranker=use_reranker)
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
