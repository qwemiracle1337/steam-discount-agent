from datetime import UTC, datetime

import pytest

from src.domain.models import DiscountAlertEvent, SteamGamePrice, WishlistItem
from src.services.wishlist_service import WishlistService, is_discount_triggered


class FakeWishlistRepo:
    def __init__(self):
        self.items: list[WishlistItem] = []
        self.notifications: list[DiscountAlertEvent] = []
        self._next_id = 1

    def upsert_item(
        self,
        user_id,
        game_title,
        target_price,
        currency="RUB",
        steam_appid=None,
        last_checked_price=None,
    ):
        item = WishlistItem(
            id=self._next_id,
            user_id=user_id,
            game_title=game_title,
            steam_appid=steam_appid,
            target_price=target_price,
            last_checked_price=last_checked_price,
            currency=currency,
            created_at=datetime.now(UTC),
        )
        self._next_id += 1
        self.items.append(item)
        return item

    def list_items(self, user_id="default"):
        return [i for i in self.items if i.user_id == user_id]

    def delete_item(self, user_id, game_title):
        before = len(self.items)
        self.items = [
            i
            for i in self.items
            if not (i.user_id == user_id and i.game_title.lower() == game_title.lower())
        ]
        return len(self.items) < before

    def update_last_price(self, wishlist_id, price, currency=None, steam_appid=None):
        pass

    def log_notification(self, event: DiscountAlertEvent):
        self.notifications.append(event)
        return len(self.notifications)

    def list_recent_notifications(self, limit=20):
        return []


class FakeSteamClient:
    def __init__(self, prices: dict[str, SteamGamePrice]):
        self._prices = prices

    def search_game(self, title: str, country_code: str | None = None, include_usd: bool = True):
        return self._prices.get(title.lower())


class FakeCheapSharkClient:
    def get_price_history(self, title: str):
        return None


def test_is_discount_triggered_boundaries():
    assert is_discount_triggered(220.0, 300.0) is True
    assert is_discount_triggered(300.0, 300.0) is True
    assert is_discount_triggered(300.01, 300.0) is False
    assert is_discount_triggered(-1.0, 300.0) is False


def test_wishlist_service_triggers_alert_when_below_target():
    repo = FakeWishlistRepo()
    steam = FakeSteamClient(
        {
            "hades": SteamGamePrice(
                appid=1145360,
                title="Hades",
                current_price=220.0,
                original_price=880.0,
                discount_percent=75,
                currency="RUB",
                store_url="https://store.steampowered.com/app/1145360/",
                current_price_usd=6.24,
                original_price_usd=24.99,
            ),
            "elden ring": SteamGamePrice(
                appid=1245620,
                title="ELDEN RING",
                current_price=2339.0,
                original_price=3599.0,
                discount_percent=35,
                currency="RUB",
                store_url="https://store.steampowered.com/app/1245620/",
                current_price_usd=38.99,
                original_price_usd=59.99,
            ),
        }
    )
    service = WishlistService(
        repo=repo,
        steam_client=steam,
        cheapshark_client=FakeCheapSharkClient(),
    )

    service.add_game("Hades", target_price=400.0, currency="RUB")
    service.add_game("Elden Ring", target_price=1500.0, currency="RUB")

    alerts = service.check_alerts()
    assert len(alerts) == 1
    assert alerts[0].game_title == "Hades"
    assert alerts[0].currency == "RUB"
    assert alerts[0].discount_percent == 75
    assert len(repo.notifications) == 1


def test_wishlist_service_rejects_negative_target_price():
    service = WishlistService(
        repo=FakeWishlistRepo(),
        steam_client=FakeSteamClient({}),
        cheapshark_client=FakeCheapSharkClient(),
    )
    with pytest.raises(ValueError):
        service.add_game("Hades", target_price=-50.0, currency="RUB")


def test_wishlist_service_rejects_currency_mismatch():
    steam = FakeSteamClient(
        {
            "cyberpunk 2077": SteamGamePrice(
                appid=1091500,
                title="Cyberpunk 2077",
                current_price=17.99,
                original_price=59.99,
                discount_percent=70,
                currency="USD",
                store_url="https://store.steampowered.com/app/1091500/",
                current_price_usd=17.99,
                original_price_usd=59.99,
            )
        }
    )
    service = WishlistService(
        repo=FakeWishlistRepo(),
        steam_client=steam,
        cheapshark_client=FakeCheapSharkClient(),
    )
    with pytest.raises(ValueError, match="USD"):
        service.add_game("Cyberpunk 2077", target_price=1500.0, currency="RUB")
