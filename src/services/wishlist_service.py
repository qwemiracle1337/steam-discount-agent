from loguru import logger

from src.domain.models import DiscountAlertEvent, WishlistItem
from src.repositories.postgres_repo import PostgresWishlistRepository
from src.services.cheapshark_client import CheapSharkClient
from src.services.steam_client import SteamStoreClient


def format_price(amount: float, currency: str) -> str:
    cur = (currency or "RUB").upper()
    if cur == "RUB":
        return f"{amount:.0f} ₽" if float(amount).is_integer() else f"{amount:.2f} ₽"
    if cur == "USD":
        return f"${amount:.2f}"
    return f"{amount:.2f} {cur}"


def is_discount_triggered(current_price: float, target_price: float) -> bool:
    """Чистое доменное правило срабатывания алерта по целевой цене."""
    return current_price >= 0.0 and current_price <= target_price + 1e-6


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

    def add_game(
        self,
        game_title: str,
        target_price: float,
        currency: str = "RUB",
        user_id: str = "default",
    ) -> WishlistItem:
        if target_price < 0:
            raise ValueError("Целевая цена не может быть отрицательной.")

        req_currency = (currency or "RUB").upper()
        cc = "US" if req_currency == "USD" else "RU"
        steam_info = self._steam.search_game(game_title, country_code=cc, include_usd=False)

        if steam_info is not None and steam_info.currency.upper() != req_currency:
            raise ValueError(
                f"Игра '{steam_info.title}' недоступна в валюте {req_currency} "
                f"(доступна в {steam_info.currency}: {format_price(steam_info.current_price, steam_info.currency)}). "
                f"Укажите целевую цену в {steam_info.currency}."
            )

        appid = steam_info.appid if steam_info else None
        cur_price = steam_info.current_price if steam_info else None
        resolved_title = steam_info.title if steam_info else game_title.strip()
        resolved_currency = steam_info.currency if steam_info else req_currency

        item = self._repo.upsert_item(
            user_id=user_id,
            game_title=resolved_title,
            target_price=target_price,
            currency=resolved_currency,
            steam_appid=appid,
            last_checked_price=cur_price,
        )
        logger.info(
            f"[Wishlist] Добавлено/обновлено: '{item.game_title}' "
            f"(цель <= {format_price(item.target_price, item.currency)}, "
            f"текущая={format_price(item.last_checked_price, item.currency) if item.last_checked_price is not None else 'н/д'})"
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
            cc = "US" if item.currency.upper() == "USD" else "RU"
            steam_info = self._steam.search_game(item.game_title, country_code=cc, include_usd=False)
            if steam_info is not None and steam_info.currency.upper() == item.currency.upper():
                cur_price = steam_info.current_price
                discount = steam_info.discount_percent
                cur_currency = steam_info.currency
                self._repo.update_last_price(item.id, cur_price, cur_currency, steam_info.appid)
            elif item.currency.upper() == "USD":
                cs_info = self._cheapshark.get_price_history(item.game_title)
                if cs_info is None:
                    continue
                cur_price = cs_info.current_best_usd
                discount = cs_info.discount_percent
                cur_currency = "USD"
                self._repo.update_last_price(item.id, cur_price, cur_currency)
            else:
                continue

            if cur_currency == item.currency and is_discount_triggered(cur_price, item.target_price):
                discount_txt = f" (скидка -{discount}%)" if discount > 0 else ""
                msg = (
                    f"Цена на «{item.game_title}» снизилась до {format_price(cur_price, cur_currency)}"
                    f"{discount_txt} - ниже вашей цели {format_price(item.target_price, item.currency)}."
                )
                ev = DiscountAlertEvent(
                    wishlist_id=item.id,
                    game_title=item.game_title,
                    target_price=item.target_price,
                    current_price=cur_price,
                    currency=cur_currency,
                    discount_percent=discount,
                    message=msg,
                )
                self._repo.log_notification(ev)
                logger.warning(f"[ALERT TRIGGERED] {msg}")
                triggered.append(ev)

        return triggered

    def list_notifications(self, limit: int = 20) -> list[dict]:
        return self._repo.list_recent_notifications(limit=limit)
