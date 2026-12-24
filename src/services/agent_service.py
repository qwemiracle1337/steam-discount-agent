import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_gigachat import GigaChat
from loguru import logger

from src.config import Settings
from src.domain.models import AgentTurnResult, GameChunk, ToolInvocationLog
from src.infrastructure.checkpointer import PostgresCheckpointerManager
from src.infrastructure.langfuse_client import create_langfuse_callback
from src.services.cheapshark_client import CheapSharkClient
from src.services.guard_service import InputGuardService
from src.services.rag_service import RagService
from src.services.steam_client import SteamStoreClient
from src.services.wishlist_service import WishlistService
from src.tools.game_tools import TURN_CHUNKS_CTX, build_agent_tools

SYSTEM_PROMPT = (
    "Ты Steam Discount Agent - умный помощник по подбору игр в Steam, проверке текущих скидок, "
    "анализу исторических минимумов цен и управлению вишлистом уведомлений.\n\n"
    "У тебя есть 4 инструмента:\n"
    "1. search_games_kb(query, top_k) - векторный поиск по базе знаний Qdrant. "
    "ВСЕГДА вызывай его, когда пользователь просит подобрать или порекомендовать игру по жанру, описанию, атмосфере или механикам.\n"
    "2. search_steam_game(title) - актуальная цена (в российском Steam в рублях RUB, а если игра недоступна в РФ - в USD), % скидки и ссылка из Steam Store API.\n"
    "3. check_price_history(title) - исторический минимум цены (all-time low в USD) и рекомендация покупки из CheapShark API.\n"
    "4. manage_wishlist(action, game_title, target_price, currency) - добавление/просмотр/удаление игр в вишлисте PostgreSQL "
    "и проверка алертов о скидках (action='add'|'list'|'remove'|'check_alerts', currency='RUB'|'USD').\n\n"
    "Правила:\n"
    "- Используй историю диалога: если пользователь ссылается на ранее найденную игру ('проверь ее цену', 'добавь ее в вишлист'), "
    "бери точное название игры из предыдущих сообщений.\n"
    "- При ответе на основе search_games_kb явно опирайся на извлеченные из Qdrant данные (название, особенности, отзывы).\n"
    "- Отвечай четко, структурированно и на русском языке. Не выдумывай цены и скидки - всегда вызывай инструменты."
)


@wrap_tool_call
def log_tool_selection_middleware(request, handler):
    """Middleware, логирующий каждый выбор инструмента агентом и его время выполнения."""
    tc = request.tool_call
    t_name = tc.get("name", "unknown")
    t_args = tc.get("args", {})
    logger.info(f"[Agent Tool Selected] >>> {t_name}({t_args})")
    t0 = time.perf_counter()
    result = handler(request)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    preview = str(getattr(result, "content", result))[:140].replace("\n", " ")
    logger.info(f"[Agent Tool Finished] <<< {t_name} ({dt_ms} ms) | preview='{preview}'")
    return result


class SteamAgentService:
    """Сервис оркестрации LangGraph-агента с памятью PostgreSQL и трейсингом Langfuse."""

    def __init__(
        self,
        settings: Settings,
        checkpointer_mgr: PostgresCheckpointerManager,
        rag_service: RagService,
        steam_client: SteamStoreClient,
        cheapshark_client: CheapSharkClient,
        wishlist_service: WishlistService,
    ):
        self._settings = settings
        self._checkpointer_mgr = checkpointer_mgr
        self._guard = InputGuardService()
        self._llm = GigaChat(
            credentials=settings.gigachat_credentials,
            model=settings.gigachat_model,
            temperature=0.1,
            verify_ssl_certs=False,
            max_retries=4,
            retry_backoff_factor=1.5,
        )
        self._tools = build_agent_tools(
            rag_service=rag_service,
            steam_client=steam_client,
            cheapshark_client=cheapshark_client,
            wishlist_service=wishlist_service,
        )
        self._agent = create_agent(
            model=self._llm,
            tools=self._tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self._checkpointer_mgr.start(),
            middleware=[log_tool_selection_middleware],
        )

    def chat(self, message: str, thread_id: str = "default-session", user_id: str = "student") -> AgentTurnResult:
        t0 = time.perf_counter()

        # Входной защитный слой: фильтрация prompt injection и маскирование PII
        guard_res = self._guard.inspect(message)
        if not guard_res.allowed:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.warning(f"[Agent Guard Blocked] thread_id='{thread_id}' | reason='{guard_res.blocked_reason}'")
            return AgentTurnResult(
                thread_id=thread_id,
                answer=(
                    "Запрос заблокирован защитным фильтром агента: "
                    f"{guard_res.blocked_reason} Пожалуйста, задайте вопрос по подбору игр или скидкам Steam."
                ),
                tools_called=[],
                retrieved_chunks=[],
                latency_ms=latency_ms,
                trace_id=None,
            )
        if guard_res.masked_pii_types:
            logger.info(
                f"[Agent Guard PII] thread_id='{thread_id}' | masked={list(guard_res.masked_pii_types)}"
            )
        safe_message = guard_res.sanitized_text

        chunks_buf: list[GameChunk] = []
        token = TURN_CHUNKS_CTX.set(chunks_buf)

        lf_handler = create_langfuse_callback(self._settings, session_id=thread_id, user_id=user_id)
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "metadata": {
                "langfuse_session_id": thread_id,
                "langfuse_user_id": user_id,
                "langfuse_tags": ["steam-discount-agent", "langgraph"],
            },
        }
        if lf_handler is not None:
            config["callbacks"] = [lf_handler]

        try:
            logger.info(f"[Agent Turn] thread_id='{thread_id}' | user='{safe_message}'")
            result = self._agent.invoke(
                {"messages": [{"role": "user", "content": safe_message}]},
                config=config,
            )
        finally:
            TURN_CHUNKS_CTX.reset(token)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        messages = result.get("messages", [])
        answer = str(messages[-1].content) if messages else ""

        # Извлекаем только инструменты, вызванные на текущем ходу (после последнего HumanMessage)
        last_human_idx = -1
        for i, m in enumerate(messages):
            if getattr(m, "type", "") == "human":
                last_human_idx = i

        tools_called: list[ToolInvocationLog] = []
        tool_results_by_id: dict[str, str] = {}
        for m in messages[last_human_idx + 1 :]:
            if getattr(m, "type", "") == "tool":
                tool_results_by_id[getattr(m, "tool_call_id", "")] = str(getattr(m, "content", ""))

        for m in messages[last_human_idx + 1 :]:
            for tc in getattr(m, "tool_calls", None) or []:
                tc_id = tc.get("id", "")
                res_preview = tool_results_by_id.get(tc_id, "")[:220]
                tools_called.append(
                    ToolInvocationLog(
                        tool_name=tc.get("name", ""),
                        arguments=tc.get("args", {}),
                        result_preview=res_preview,
                    )
                )

        trace_id = getattr(lf_handler, "last_trace_id", None) if lf_handler is not None else None
        logger.info(
            f"[Agent Done] thread_id='{thread_id}' | latency={latency_ms}ms | "
            f"tools={[t.tool_name for t in tools_called]} | chunks={len(chunks_buf)}"
        )
        return AgentTurnResult(
            thread_id=thread_id,
            answer=answer,
            tools_called=tools_called,
            retrieved_chunks=chunks_buf,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
