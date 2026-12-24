import json
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langchain_gigachat import GigaChat
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics._context_precision import LLMContextPrecisionWithReference
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics._faithfulness import Faithfulness
from ragas.run_config import RunConfig

from src.config import get_settings
from src.infrastructure.langfuse_client import get_langfuse_client
from src.infrastructure.logging import configure_logging
from src.repositories.qdrant_repo import QdrantGameRepository
from src.services.rag_service import RagService, compute_retrieval_metrics

warnings.filterwarnings("ignore")

DATASET_NAME = "steam_games_rag_eval_v2"
RUN_NAME = "qdrant_rerank_ragas_eval"
RAGAS_SAMPLE_INDICES = [0, 1, 2, 4, 7, 8, 10, 12]


def generate_grounded_answer(llm: GigaChat, query: str, contexts: list[str]) -> str:
    ctx_block = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = (
        "Ответь на вопрос пользователя на русском языке, опираясь ТОЛЬКО на приведенный контекст из базы знаний Qdrant.\n"
        "Дай полный связный ответ из 2-3 предложений: укажи название подходящей игры (или игр) и кратко поясни, "
        "какими фактами из контекста она соответствует критериям вопроса. Не отвечай одним словом и не придумывай фактов вне контекста.\n\n"
        f"КОНТЕКСТ:\n{ctx_block}\n\n"
        f"ВОПРОС: {query}\n"
        "ОТВЕТ:"
    )
    resp = llm.invoke(prompt)
    return str(resp.content).strip()


def run_ragas_evaluation(settings, reranked_items: list[dict]) -> dict[str, object]:
    """Запускает реальную оценку RAGAS (Faithfulness, Answer Relevancy, Context Precision, Context Recall)."""
    rag_llm = GigaChat(
        credentials=settings.gigachat_credentials,
        model=settings.gigachat_model,
        temperature=0.05,
        verify_ssl_certs=False,
        max_retries=4,
        retry_backoff_factor=1.5,
    )
    judge_llm = LangchainLLMWrapper(
        GigaChat(
            credentials=settings.gigachat_credentials,
            model=settings.gigachat_model,
            temperature=0.01,
            verify_ssl_certs=False,
            max_retries=4,
            retry_backoff_factor=1.5,
        )
    )
    judge_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
    )

    samples: list[SingleTurnSample] = []
    subset_records: list[dict] = []

    logger.info(f"Генерация RAG-ответов для RAGAS на {len(RAGAS_SAMPLE_INDICES)} репрезентативных запросах...")
    for idx in RAGAS_SAMPLE_INDICES:
        item = reranked_items[idx]
        contexts = item["retrieved_contexts"][:3]
        answer = generate_grounded_answer(rag_llm, item["query"], contexts)
        samples.append(
            SingleTurnSample(
                user_input=item["query"],
                response=answer,
                retrieved_contexts=contexts,
                reference=item["ground_truth"],
            )
        )
        subset_records.append(
            {
                "query_index": idx,
                "query": item["query"],
                "answer": answer,
                "ground_truth": item["ground_truth"],
            }
        )

    logger.info("Запуск RAGAS evaluate (max_workers=1 для стабильности GigaChat-2)...")
    ds = EvaluationDataset(samples=samples)
    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    res = evaluate(
        dataset=ds,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=RunConfig(max_workers=1, timeout=120, max_retries=3),
        show_progress=False,
    )
    df = res.to_pandas()

    metric_col_map = {
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy",
        "llm_context_precision_with_reference": "context_precision",
        "context_recall": "context_recall",
    }
    summary: dict[str, float] = {}
    for raw_col, clean_name in metric_col_map.items():
        if raw_col in df.columns:
            vals = df[raw_col].dropna().astype(float)
            summary[clean_name] = round(float(vals.mean()), 4) if len(vals) > 0 else 0.0
        else:
            summary[clean_name] = 0.0

    per_sample: list[dict] = []
    for rec, (_, row) in zip(subset_records, df.iterrows()):
        scores = {}
        for raw_col, clean_name in metric_col_map.items():
            val = row.get(raw_col)
            scores[clean_name] = None if (val is None or (isinstance(val, float) and np.isnan(val))) else round(float(val), 4)
        per_sample.append({**rec, **scores})

    return {"sample_size": len(samples), "summary": summary, "items": per_sample}


def plot_combined_metrics(
    dense_summary: dict[str, float],
    rerank_summary: dict[str, float],
    ragas_summary: dict[str, float],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Панель 1: Сравнение IR-метрик (Dense vs Cross-Encoder Rerank)
    ir_labels = ["Hit@1", "Hit@3", "Recall@3", "MRR@5", "NDCG@5"]
    ir_keys = ["hit@1", "hit@3", "recall@3", "mrr@5", "ndcg@5"]
    x = np.arange(len(ir_labels))
    w = 0.36
    dense_vals = [dense_summary[k] for k in ir_keys]
    rerank_vals = [rerank_summary[k] for k in ir_keys]

    b1 = ax1.bar(x - w / 2, dense_vals, width=w, label="Qdrant Dense (e5-small)", color="#94a3b8")
    b2 = ax1.bar(x + w / 2, rerank_vals, width=w, label="Qdrant + Cross-Encoder", color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ir_labels)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("Retrieval Quality: Dense vs Reranker (N=16)")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Панель 2: RAGAS (end-to-end качество RAG)
    ragas_labels = ["Faithfulness", "Answer\nRelevancy", "Context\nPrecision", "Context\nRecall"]
    ragas_keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    ragas_vals = [ragas_summary.get(k, 0.0) for k in ragas_keys]
    ragas_colors = ["#16a34a", "#0891b2", "#7c3aed", "#ea580c"]

    b3 = ax2.bar(ragas_labels, ragas_vals, color=ragas_colors, width=0.55)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Score")
    ax2.set_title(f"RAGAS End-to-End Evaluation (GigaChat-2, N={len(RAGAS_SAMPLE_INDICES)})")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    for bar, val in zip(b3, ragas_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    logger.info(f"Сводный график IR + RAGAS сохранен в {output_path}")


def upload_to_langfuse(
    settings,
    rag: RagService,
    eval_items: list[dict],
    ragas_by_query: dict[str, dict],
) -> dict[str, object]:
    lf = get_langfuse_client(settings)
    if lf is None:
        return {"uploaded": False, "reason": "Langfuse keys not configured"}

    try:
        lf.create_dataset(
            name=DATASET_NAME,
            description=(
                "Steam Discount Agent RAG eval dataset v2: 16 paraphrased Russian queries "
                "(12 single-target + 4 multi-relevant) for IR & RAGAS evaluation."
            ),
            metadata={
                "embedding_model": settings.embedding_model,
                "reranker_model": settings.reranker_model,
                "collection": settings.qdrant_collection,
            },
        )
    except Exception as exc:
        logger.info(f"Датасет '{DATASET_NAME}' уже существует или обновлен: {exc}")

    for idx, item in enumerate(eval_items, start=1):
        lf.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"steam-rag-v2-q-{idx:02d}",
            input={"query": item["query"]},
            expected_output={
                "relevant_doc_ids": item["relevant_doc_ids"],
                "ground_truth": item["ground_truth"],
            },
            metadata={"query_index": idx, "multi_relevant": len(item["relevant_doc_ids"]) > 1},
        )

    logger.info(f"В Langfuse загружен датасет '{DATASET_NAME}' ({len(eval_items)} items).")

    from langfuse import Evaluation

    dataset = lf.get_dataset(DATASET_NAME)

    def retrieval_task(*, item, **kwargs):
        q = item.input["query"] if isinstance(item.input, dict) else str(item.input)
        chunks = rag.search_games(q, top_k=5, use_reranker=True)
        ragas_rec = ragas_by_query.get(q)
        return {
            "retrieved_doc_ids": [c.doc_id for c in chunks],
            "top3_titles": [c.title for c in chunks[:3]],
            "top3_scores": [c.score for c in chunks[:3]],
            "rag_answer": ragas_rec["answer"] if ragas_rec else None,
        }

    def combined_evaluator(*, input, output, expected_output, **kwargs):
        q = input["query"] if isinstance(input, dict) else str(input)
        ranked_ids = (output or {}).get("retrieved_doc_ids", [])
        relevant_ids = (expected_output or {}).get("relevant_doc_ids", [])
        m = compute_retrieval_metrics(ranked_ids, relevant_ids)
        evals = [
            Evaluation(name="hit_at_1", value=m["hit@1"]),
            Evaluation(name="hit_at_3", value=m["hit@3"]),
            Evaluation(name="recall_at_3", value=m["recall@3"]),
            Evaluation(name="mrr_at_5", value=m["mrr@5"]),
            Evaluation(name="ndcg_at_5", value=m["ndcg@5"]),
        ]
        ragas_rec = ragas_by_query.get(q)
        if ragas_rec:
            for metric_key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
                v = ragas_rec.get(metric_key)
                if v is not None:
                    evals.append(Evaluation(name=f"ragas_{metric_key}", value=float(v)))
        return evals

    if hasattr(dataset, "run_experiment"):
        exp_res = dataset.run_experiment(
            name=RUN_NAME,
            description="Qdrant + Cross-Encoder Reranking + RAGAS (GigaChat-2)",
            task=retrieval_task,
            evaluators=[combined_evaluator],
            max_concurrency=1,
        )
    else:
        exp_res = lf.run_experiment(
            name=RUN_NAME,
            description="Qdrant + Cross-Encoder Reranking + RAGAS (GigaChat-2)",
            data=dataset.items,
            task=retrieval_task,
            evaluators=[combined_evaluator],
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

    rag = RagService(
        qdrant_repo=repo,
        embedding_model_name=settings.embedding_model,
        reranker_model_name=settings.reranker_model,
        use_reranker=True,
    )

    t0 = time.perf_counter()
    dense_report = rag.evaluate_dataset(eval_path, top_k=5, use_reranker=False)
    dense_ms = round((time.perf_counter() - t0) * 1000.0 / len(dense_report["items"]), 1)

    t1 = time.perf_counter()
    rerank_report = rag.evaluate_dataset(eval_path, top_k=5, use_reranker=True)
    rerank_ms = round((time.perf_counter() - t1) * 1000.0 / len(rerank_report["items"]), 1)

    logger.info("=== Сравнение IR-метрик: Qdrant Dense vs Qdrant + Cross-Encoder Reranking ===")
    logger.info(f"  Dense  ({dense_ms} ms/q): {dense_report['summary']}")
    logger.info(f"  Rerank ({rerank_ms} ms/q): {rerank_report['summary']}")

    ragas_report = run_ragas_evaluation(settings, rerank_report["items"])
    logger.info("=== Итоговые метрики RAGAS (GigaChat-2 judge) ===")
    logger.info(f"  RAGAS: {ragas_report['summary']}")

    plot_combined_metrics(
        dense_report["summary"],
        rerank_report["summary"],
        ragas_report["summary"],
        docs_dir / "rag_metrics.png",
    )

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    ragas_by_query = {it["query"]: it for it in ragas_report["items"]}
    lf_status = upload_to_langfuse(settings, rag, eval_items, ragas_by_query)

    full_report = {
        "dense_baseline": {
            "avg_latency_ms": dense_ms,
            "summary": dense_report["summary"],
        },
        "reranked": {
            "avg_latency_ms": rerank_ms,
            "summary": rerank_report["summary"],
            "items": rerank_report["items"],
        },
        "ragas": ragas_report,
        "langfuse": lf_status,
    }
    report_path = docs_dir / "eval_report.json"
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Полный отчет IR + RAGAS сохранен в {report_path}")


if __name__ == "__main__":
    main()
