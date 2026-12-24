from datetime import UTC, datetime

import httpx
from loguru import logger

from src.domain.models import DealHistory

USER_AGENT = "SteamDiscountAgent/1.0 (https://github.com/qwemiracle1337/steam-discount-agent)"


class CheapSharkClient:
    """Клиент CheapShark API для проверки текущих скидок и исторического минимума цены."""

    def __init__(self, timeout: float = 12.0):
        self._timeout = timeout
        self._headers = {"User-Agent": USER_AGENT}

    def get_price_history(self, title: str) -> DealHistory | None:
        clean = (title or "").strip()
        if not clean:
            return None

        try:
            with httpx.Client(timeout=self._timeout, headers=self._headers) as client:
                r_search = client.get(
                    "https://www.cheapshark.com/api/1.0/games",
                    params={"title": clean, "limit": 5},
                )
                r_search.raise_for_status()
                games = r_search.json() or []
                if not games:
                    return None

                # Предпочитаем точное совпадение названия со steamAppID, затем вхождение
                target_lower = clean.lower()
                best = next(
                    (
                        g
                        for g in games
                        if g.get("steamAppID")
                        and str(g.get("external", "")).strip().lower() == target_lower
                    ),
                    None,
                )
                if best is None:
                    best = next(
                        (
                            g
                            for g in games
                            if g.get("steamAppID")
                            and target_lower in str(g.get("external", "")).lower()
                        ),
                        games[0],
                    )
                game_id = str(best["gameID"])
                r_detail = client.get(
                    "https://www.cheapshark.com/api/1.0/games",
                    params={"id": game_id},
                )
                r_detail.raise_for_status()
                detail = r_detail.json()

                info = detail.get("info") or {}
                cheapest_ever = detail.get("cheapestPriceEver") or {}
                deals = detail.get("deals") or []

                cheapest_price = float(cheapest_ever.get("price", best.get("cheapest", 0.0)))
                cheapest_ts = int(cheapest_ever.get("date", 0) or 0)
                cheapest_date = (
                    datetime.fromtimestamp(cheapest_ts, tz=UTC).strftime("%Y-%m-%d")
                    if cheapest_ts > 0
                    else "неизвестно"
                )

                if deals:
                    best_deal = min(deals, key=lambda d: float(d.get("price", 9999)))
                    cur_best = float(best_deal.get("price", cheapest_price))
                    retail = float(best_deal.get("retailPrice", cur_best))
                    discount = round(float(best_deal.get("savings", 0.0)))
                else:
                    cur_best = float(best.get("cheapest", cheapest_price))
                    retail = cur_best
                    discount = 0

                if cur_best <= cheapest_price * 1.05:
                    rec = "Отличная цена: сейчас на уровне исторического минимума, можно брать."
                elif discount >= 50:
                    rec = f"Хорошая скидка (-{discount}%), но исторический минимум был ${cheapest_price:.2f} ({cheapest_date})."
                else:
                    rec = f"Скидка небольшая (-{discount}%). Рекомендуется поставить алерт ближе к минимуму ${cheapest_price:.2f}."

                return DealHistory(
                    title=str(info.get("title", best.get("external", clean))),
                    steam_appid=info.get("steamAppID") or best.get("steamAppID"),
                    current_best_usd=round(cur_best, 2),
                    retail_price_usd=round(retail, 2),
                    cheapest_ever_usd=round(cheapest_price, 2),
                    cheapest_ever_date=cheapest_date,
                    discount_percent=discount,
                    recommendation=rec,
                )
        except Exception as exc:
            logger.error(f"Ошибка CheapShark API для '{clean}': {type(exc).__name__}: {exc}")
            return None
