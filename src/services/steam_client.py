import httpx
from loguru import logger

from src.domain.models import SteamGamePrice

USER_AGENT = "SteamDiscountAgent/1.0 (https://github.com/qwemiracle1337/steam-discount-agent)"


class SteamStoreClient:
    """Клиент публичного Steam Store API (поиск игр и актуальные цены/скидки)."""

    def __init__(self, timeout: float = 12.0):
        self._timeout = timeout
        self._headers = {"User-Agent": USER_AGENT}

    def search_game(self, title: str) -> SteamGamePrice | None:
        clean = (title or "").strip()
        if not clean:
            return None

        try:
            with httpx.Client(timeout=self._timeout, headers=self._headers) as client:
                resp = client.get(
                    "https://store.steampowered.com/api/storesearch/",
                    params={"term": clean, "l": "russian", "cc": "US"},
                )
                resp.raise_for_status()
                items = resp.json().get("items") or []
                if not items:
                    return None

                target_lower = clean.lower()
                exact = [
                    it for it in items if str(it.get("name", "")).strip().lower() == target_lower
                ]
                top = exact[0] if exact else items[0]
                appid = int(top["id"])
                name = str(top.get("name", clean))
                price_info = top.get("price") or {}
                final_cents = int(price_info.get("final", 0))
                initial_cents = int(price_info.get("initial", final_cents))
                currency = str(price_info.get("currency", "USD"))

                discount = 0
                if initial_cents > 0 and final_cents < initial_cents:
                    discount = round((1.0 - final_cents / initial_cents) * 100)

                # Добираем короткое описание и точную скидку из appdetails
                short_desc = ""
                try:
                    det_resp = client.get(
                        "https://store.steampowered.com/api/appdetails",
                        params={"appids": str(appid), "l": "russian", "cc": "US"},
                    )
                    if det_resp.status_code == 200:
                        app_node = det_resp.json().get(str(appid), {})
                        if app_node.get("success") and app_node.get("data"):
                            d = app_node["data"]
                            short_desc = str(d.get("short_description", ""))[:260]
                            po = d.get("price_overview")
                            if po:
                                final_cents = int(po.get("final", final_cents))
                                initial_cents = int(po.get("initial", initial_cents))
                                discount = int(po.get("discount_percent", discount))
                                currency = str(po.get("currency", currency))
                except Exception:
                    pass

                return SteamGamePrice(
                    appid=appid,
                    title=name,
                    current_price_usd=round(final_cents / 100.0, 2),
                    original_price_usd=round(initial_cents / 100.0, 2),
                    discount_percent=discount,
                    currency=currency,
                    store_url=f"https://store.steampowered.com/app/{appid}/",
                    short_description=short_desc,
                )
        except Exception as exc:
            logger.error(f"Ошибка Steam Store API для '{clean}': {type(exc).__name__}: {exc}")
            return None
