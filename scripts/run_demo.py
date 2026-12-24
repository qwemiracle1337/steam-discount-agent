import json
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg
from loguru import logger

from src.api.dependencies import build_container
from src.infrastructure.langfuse_client import flush_langfuse

DEMO_TURNS = [
    "Посоветуй динамичный изометрический рогалик по древнегреческой мифологии с отличными отзывами.",
    "Сколько сейчас стоит первая рекомендованная игра в Steam?",
    "Проверь ее исторический минимум цены и скажи, стоит ли покупать прямо сейчас.",
    "Добавь эту игру в мой вишлист с целевой ценой 30 долларов, а затем проверь скидки по вишлисту.",
    "Покажи весь мой текущий вишлист.",
]


def count_postgres_checkpoints(dsn: str, thread_id: str) -> int:
    with psycopg.connect(dsn) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s;",
            (thread_id,),
        ).fetchone()
    return int(row[0]) if row else 0


def main() -> None:
    container = build_container()
    container.startup()
    thread_id = f"demo-{uuid.uuid4().hex[:8]}"
    turns_log: list[dict] = []

    try:
        agent = container.get_agent()
        logger.info(f"=== Старт многоходовой демонстрации (thread_id='{thread_id}') ===")

        for idx, user_msg in enumerate(DEMO_TURNS, start=1):
            logger.info(f"\n--- Ход #{idx} ---")
            res = agent.chat(message=user_msg, thread_id=thread_id, user_id="demo-student")
            turns_log.append(
                {
                    "turn": idx,
                    "user_message": user_msg,
                    "answer": res.answer,
                    "tools_called": [asdict(t) for t in res.tools_called],
                    "retrieved_chunks": [asdict(c) for c in res.retrieved_chunks],
                    "latency_ms": res.latency_ms,
                    "trace_id": res.trace_id,
                }
            )
            logger.info(f"Ответ агента (#{idx}):\n{res.answer}")

        n_checkpoints = count_postgres_checkpoints(container.settings.postgres_dsn, thread_id)
        logger.info(
            f"=== Память PostgreSQL: сохранено {n_checkpoints} checkpoint-записей для thread_id='{thread_id}' ==="
        )

        # Собираем список всех уникальных инструментов, вызванных за диалог
        unique_tools = sorted(
            {tc["tool_name"] for t in turns_log for tc in t["tools_called"]}
        )
        summary = {
            "thread_id": thread_id,
            "postgres_checkpoints_count": n_checkpoints,
            "unique_tools_used": unique_tools,
            "turns": turns_log,
        }
        out_path = PROJECT_ROOT / "docs" / "demo_run.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"Лог демонстрации сохранен в {out_path}")
        logger.info(f"Использованные инструменты за диалог: {unique_tools}")

        flush_langfuse(container.settings)
    finally:
        container.shutdown()


if __name__ == "__main__":
    main()
