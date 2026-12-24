import json
from contextvars import ContextVar

from langchain_core.tools import tool
from loguru import logger

from src.domain.models import GameChunk
from src.services.cheapshark_client import CheapSharkClient
from src.services.rag_service import RagService
from src.services.steam_client import SteamStoreClient
from src.services.wishlist_service import WishlistService

# Per-turn буфер для передачи извлеченных Qdrant-чанков в API/UI без глобальных гонок
TURN_CHUNKS_CTX: ContextVar[list[GameChunk] | None] = ContextVar("turn_chunks", default=None)


def build_agent_tools(
    rag_service: RagService,
    steam_client: SteamStoreClient,
    cheapshark_client: CheapSharkClient,
    wishlist_service: WishlistService,
):
    """Создает 4 тонких LangChain @tool-адаптера поверх сервисного слоя."""

    @tool
    def search_games_kb(query: str, top_k: int = 3) -> str:
        """Семантический векторный поиск по базе знаний Steam-игр в Qdrant с Cross-Encoder реранкингом.
        Используй, когда пользователь просит подобрать или порекомендовать игру по жанру,
        атмосфере, механикам, наличию кооператива, отзывам или системным требованиям.
        """
        chunks = rag_service.search_games(
            query=query,
            top_k=max(1, min(int(top_k), 5)),
            min_score=0.15,
        )
        buf = TURN_CHUNKS_CTX.get()
        if buf is not None:
            buf.extend(chunks)

        if not chunks:
            return "В базе знаний Qdrant не найдено достаточно релевантных игр по этому запросу."

        payload = [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "score": c.score,
                "genres": c.genres,
                "coop": c.coop,
                "base_price_usd": c.base_price_usd,
                "review_summary": c.review_summary,
                "content": c.content,
            }
            for c in chunks
        ]
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def search_steam_game(title: str) -> str:
        """Получает актуальную цену (в российском Steam в RUB, при недоступности - в USD),
        процент скидки, appid и описание конкретной игры из Steam Store API.
        """
        logger.info(f"[Tool:search_steam_game] Запрос к Steam Store API: title='{title}'")
        info = steam_client.search_game(title)
        if info is None:
            return f"Игра '{title}' не найдена в Steam Store API."
        return json.dumps(
            {
                "appid": info.appid,
                "title": info.title,
                "current_price": info.current_price,
                "original_price": info.original_price,
                "currency": info.currency,
                "discount_percent": info.discount_percent,
                "current_price_usd": info.current_price_usd,
                "store_url": info.store_url,
                "short_description": info.short_description,
            },
            ensure_ascii=False,
        )

    @tool
    def check_price_history(title: str) -> str:
        """Проверяет историю скидок и исторический минимум цены (all-time low в USD) игры
        через CheapShark API и выдает рекомендацию, выгодно ли покупать сейчас.
        """
        logger.info(f"[Tool:check_price_history] Запрос к CheapShark API: title='{title}'")
        hist = cheapshark_client.get_price_history(title)
        if hist is None:
            return f"История цен для '{title}' не найдена в CheapShark API."
        return json.dumps(
            {
                "title": hist.title,
                "steam_appid": hist.steam_appid,
                "current_best_usd": hist.current_best_usd,
                "retail_price_usd": hist.retail_price_usd,
                "cheapest_ever_usd": hist.cheapest_ever_usd,
                "cheapest_ever_date": hist.cheapest_ever_date,
                "discount_percent": hist.discount_percent,
                "recommendation": hist.recommendation,
            },
            ensure_ascii=False,
        )

    @tool
    def manage_wishlist(
        action: str,
        game_title: str = "",
        target_price: float = 0.0,
        currency: str = "RUB",
    ) -> str:
        """Управляет вишлистом отслеживания скидок в PostgreSQL.
        Параметр action:
        - 'add' - добавить игру с целевой ценой target_price (по умолчанию в RUB);
        - 'list' - показать все отслеживаемые игры в вишлисте;
        - 'remove' - удалить игру game_title из вишлиста;
        - 'check_alerts' - проверить актуальные цены и сгенерировать уведомления о скидках.
        """
        act = (action or "").strip().lower()
        logger.info(
            f"[Tool:manage_wishlist] action='{act}', game_title='{game_title}', "
            f"target_price={target_price} {currency}"
        )

        if act == "add":
            if not game_title.strip():
                return "Ошибка: укажите название игры для добавления в вишлист."
            try:
                item = wishlist_service.add_game(
                    game_title=game_title,
                    target_price=float(target_price),
                    currency=currency,
                )
            except ValueError as exc:
                return f"Ошибка валидации: {exc}"
            return json.dumps(
                {
                    "status": "added",
                    "id": item.id,
                    "game_title": item.game_title,
                    "target_price": item.target_price,
                    "last_checked_price": item.last_checked_price,
                    "currency": item.currency,
                },
                ensure_ascii=False,
            )

        if act == "list":
            items = wishlist_service.list_games()
            return json.dumps(
                [
                    {
                        "id": it.id,
                        "game_title": it.game_title,
                        "target_price": it.target_price,
                        "last_checked_price": it.last_checked_price,
                        "currency": it.currency,
                    }
                    for it in items
                ],
                ensure_ascii=False,
            )

        if act == "remove":
            deleted = wishlist_service.remove_game(game_title)
            return json.dumps(
                {"status": "deleted" if deleted else "not_found", "game_title": game_title},
                ensure_ascii=False,
            )

        if act == "check_alerts":
            events = wishlist_service.check_alerts()
            return json.dumps(
                {
                    "triggered_count": len(events),
                    "alerts": [
                        {
                            "game_title": e.game_title,
                            "current_price": e.current_price,
                            "target_price": e.target_price,
                            "currency": e.currency,
                            "discount_percent": e.discount_percent,
                            "message": e.message,
                        }
                        for e in events
                    ],
                },
                ensure_ascii=False,
            )

        return f"Неизвестное действие '{action}'. Поддерживаются: add, list, remove, check_alerts."

    return [search_games_kb, search_steam_game, check_price_history, manage_wishlist]
