from loguru import logger

from src.domain.models import DiscountAlertEvent, WishlistItem
from src.repositories.postgres_repo import PostgresWishlistRepository
from src.services.cheapshark_client import CheapSharkClient
from src.services.steam_client import SteamStoreClient


def is_discount_triggered(current_price_usd: float, target_price_usd: float) -> bool:
    """Чистое доменное правило срабатывания алерта по целевой цене."""
    return current_price_usd >= 0.0 and current_price_usd <= target_price_usd + 1e-6


class WishlistService:
    """Сервис управления вишлистом и проверки скидок с сохранением уведомлений в PostgreSQL."""

    def __init__(
        self,
        repo: PostgresWishlistRepository,
        steam_client: SteamStoreClient,
        cheapshark_client: CheapSharkClient,
    ):
        self._repo = repo
        self._steam = steam_client
        self._cheapshark = cheapshark_client

    def add_game(self, game_title: str, target_price_usd: float, user_id: str = "default") -> WishlistItem:
        if target_price_usd < 0:
            raise ValueError("Целевая цена не может быть отрицательной.")
        steam_info = self._steam.search_game(game_title)
        appid = steam_info.appid if steam_info else None
        cur_price = steam_info.current_price_usd if steam_info else None
        resolved_title = steam_info.title if steam_info else game_title.strip()

        item = self._repo.upsert_item(
            user_id=user_id,
            game_title=resolved_title,
            target_price_usd=target_price_usd,
            steam_appid=appid,
            last_checked_price_usd=cur_price,
        )
        logger.info(
            f"[Wishlist] Добавлено/обновлено: '{item.game_title}' "
            f"(target <= ${item.target_price_usd:.2f}, current={item.last_checked_price_usd})"
        )
        return item

    def list_games(self, user_id: str = "default") -> list[WishlistItem]:
        return self._repo.list_items(user_id=user_id)

    def remove_game(self, game_title: str, user_id: str = "default") -> bool:
        return self._repo.delete_item(user_id=user_id, game_title=game_title)

    def check_alerts(self, user_id: str = "default") -> list[DiscountAlertEvent]:
        items = self._repo.list_items(user_id=user_id)
        triggered: list[DiscountAlertEvent] = []

        for item in items:
            steam_info = self._steam.search_game(item.game_title)
            if steam_info is not None:
                cur_price = steam_info.current_price_usd
                discount = steam_info.discount_percent
                self._repo.update_last_price(item.id, cur_price, steam_info.appid)
            else:
                cs_info = self._cheapshark.get_price_history(item.game_title)
                if cs_info is None:
                    continue
                cur_price = cs_info.current_best_usd
                discount = cs_info.discount_percent
                self._repo.update_last_price(item.id, cur_price)

            if is_discount_triggered(cur_price, item.target_price_usd):
                msg = (
                    f"СКИДКА! Игра '{item.game_title}' сейчас стоит ${cur_price:.2f} "
                    f"(скидка -{discount}%), что не выше вашей цели ${item.target_price_usd:.2f}."
                )
                ev = DiscountAlertEvent(
                    wishlist_id=item.id,
                    game_title=item.game_title,
                    target_price_usd=item.target_price_usd,
                    current_price_usd=cur_price,
                    discount_percent=discount,
                    message=msg,
                )
                self._repo.log_notification(ev)
                logger.warning(f"[ALERT TRIGGERED] {msg}")
                triggered.append(ev)

        return triggered

    def list_notifications(self, limit: int = 20) -> list[dict]:
        return self._repo.list_recent_notifications(limit=limit)
