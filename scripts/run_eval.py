import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import get_settings
from src.infrastructure.langfuse_client import get_langfuse_client
from src.infrastructure.logging import configure_logging
from src.repositories.qdrant_repo import QdrantGameRepository
from src.services.rag_service import RagService, compute_retrieval_metrics

DATASET_NAME = "steam_games_rag_eval_v1"
RUN_NAME = "qdrant_e5_small_top5"


def plot_metrics(summary: dict[str, float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Hit@1", "Hit@3", "Recall@3", "MRR@5", "NDCG@5"]
    values = [
        summary["hit@1"],
        summary["hit@3"],
        summary["recall@3"],
        summary["mrr@5"],
        summary["ndcg@5"],
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#2563eb", "#16a34a", "#0891b2", "#7c3aed", "#ea580c"]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Качество векторного поиска Qdrant (intfloat/multilingual-e5-small, N=16)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"График метрик сохранен в {output_path}")


def upload_to_langfuse(
    settings,
    rag: RagService,
    eval_items: list[dict],
) -> dict[str, object]:
    lf = get_langfuse_client(settings)
    if lf is None:
        return {"uploaded": False, "reason": "Langfuse keys not configured"}

    try:
        lf.create_dataset(
            name=DATASET_NAME,
            description=(
                "Eval dataset for Steam Discount Agent Qdrant vector retrieval "
                "(16 Russian queries with labeled relevant_doc_ids and ground_truth)."
            ),
            metadata={"embedding_model": settings.embedding_model, "collection": settings.qdrant_collection},
        )
    except Exception as exc:
        logger.info(f"Датасет '{DATASET_NAME}' уже существует или обновлен: {exc}")

    for idx, item in enumerate(eval_items, start=1):
        lf.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"steam-rag-q-{idx:02d}",
            input={"query": item["query"]},
            expected_output={
                "relevant_doc_ids": item["relevant_doc_ids"],
                "ground_truth": item["ground_truth"],
            },
            metadata={"query_index": idx},
        )

    logger.info(f"В Langfuse загружен датасет '{DATASET_NAME}' ({len(eval_items)} items).")

    # Запускаем Langfuse Dataset Experiment для фиксации метрик по каждому запросу в UI
    from langfuse import Evaluation

    dataset = lf.get_dataset(DATASET_NAME)

    def retrieval_task(*, item, **kwargs):
        q = item.input["query"] if isinstance(item.input, dict) else str(item.input)
        chunks = rag.search_games(q, top_k=5)
        return {
            "retrieved_doc_ids": [c.doc_id for c in chunks],
            "top3_titles": [c.title for c in chunks[:3]],
            "top3_scores": [c.score for c in chunks[:3]],
        }

    def retrieval_evaluator(*, output, expected_output, **kwargs):
        ranked_ids = (output or {}).get("retrieved_doc_ids", [])
        relevant_ids = (expected_output or {}).get("relevant_doc_ids", [])
        m = compute_retrieval_metrics(ranked_ids, relevant_ids)
        return [
            Evaluation(name="hit_at_1", value=m["hit@1"]),
            Evaluation(name="hit_at_3", value=m["hit@3"]),
            Evaluation(name="recall_at_3", value=m["recall@3"]),
            Evaluation(name="mrr_at_5", value=m["mrr@5"]),
            Evaluation(name="ndcg_at_5", value=m["ndcg@5"]),
        ]

    if hasattr(dataset, "run_experiment"):
        exp_res = dataset.run_experiment(
            name=RUN_NAME,
            description="Qdrant cosine retrieval evaluation with intfloat/multilingual-e5-small",
            task=retrieval_task,
            evaluators=[retrieval_evaluator],
            max_concurrency=1,
        )
    else:
        exp_res = lf.run_experiment(
            name=RUN_NAME,
            description="Qdrant cosine retrieval evaluation with intfloat/multilingual-e5-small",
            data=dataset.items,
            task=retrieval_task,
            evaluators=[retrieval_evaluator],
            max_concurrency=1,
        )

    lf.flush()
    logger.info(f"Эксперимент '{RUN_NAME}' в Langfuse завершен и отправлен (flushed).")
    return {
        "uploaded": True,
        "dataset_name": DATASET_NAME,
        "run_name": RUN_NAME,
        "items_count": len(eval_items),
        "experiment_url": getattr(exp_res, "experiment_url", None),
    }


def main() -> None:
    configure_logging()
    settings = get_settings()
    eval_path = PROJECT_ROOT / "data" / "rag_eval_dataset.json"
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    repo = QdrantGameRepository(settings.qdrant_url, settings.qdrant_collection)
    if not repo.ping() or repo.count() == 0:
        raise RuntimeError(
            "Коллекция Qdrant пуста или недоступна. Сначала выполните: uv run python scripts/index_qdrant.py"
        )

    rag = RagService(qdrant_repo=repo, embedding_model_name=settings.embedding_model)
    report = rag.evaluate_dataset(eval_path, top_k=5)

    logger.info("=== Итоговые метрики качества векторного поиска Qdrant ===")
    for k, v in report["summary"].items():
        logger.info(f"  {k}: {v:.4f}")

    plot_metrics(report["summary"], docs_dir / "rag_metrics.png")

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    lf_status = upload_to_langfuse(settings, rag, eval_items)
    report["langfuse"] = lf_status

    report_path = docs_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Отчет оценки сохранен в {report_path}")


if __name__ == "__main__":
    main()
