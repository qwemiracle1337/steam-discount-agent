import httpx
from loguru import logger

from src.domain.models import SteamGamePrice

USER_AGENT = "SteamDiscountAgent/1.0 (https://github.com/qwemiracle1337/steam-discount-agent)"


class SteamStoreClient:
    """Клиент публичного Steam Store API (приоритет цен RU в RUB, fallback на US в USD)."""

    def __init__(self, timeout: float = 12.0, default_country: str = "RU"):
        self._timeout = timeout
        self._default_country = default_country
        self._headers = {"User-Agent": USER_AGENT}

    def _fetch_for_country(
        self,
        client: httpx.Client,
        clean_title: str,
        country_code: str,
    ) -> dict | None:
        resp = client.get(
            "https://store.steampowered.com/api/storesearch/",
            params={"term": clean_title, "l": "russian", "cc": country_code},
        )
        resp.raise_for_status()
        items = resp.json().get("items") or []
        if not items:
            return None

        target_lower = clean_title.lower()
        exact = [it for it in items if str(it.get("name", "")).strip().lower() == target_lower]
        top = exact[0] if exact else items[0]

        appid = int(top["id"])
        name = str(top.get("name", clean_title))
        price_info = top.get("price") or {}
        if not price_info:
            return None

        final_minor = int(price_info.get("final", 0))
        initial_minor = int(price_info.get("initial", final_minor))
        currency = str(price_info.get("currency", "RUB" if country_code == "RU" else "USD"))

        discount = 0
        if initial_minor > 0 and final_minor < initial_minor:
            discount = round((1.0 - final_minor / initial_minor) * 100)

        short_desc = ""
        try:
            det_resp = client.get(
                "https://store.steampowered.com/api/appdetails",
                params={"appids": str(appid), "l": "russian", "cc": country_code},
            )
            if det_resp.status_code == 200:
                app_node = det_resp.json().get(str(appid), {})
                if app_node.get("success") and app_node.get("data"):
                    d = app_node["data"]
                    short_desc = str(d.get("short_description", ""))[:260]
                    po = d.get("price_overview")
                    if po:
                        final_minor = int(po.get("final", final_minor))
                        initial_minor = int(po.get("initial", initial_minor))
                        discount = int(po.get("discount_percent", discount))
                        currency = str(po.get("currency", currency))
        except Exception:
            pass

        return {
            "appid": appid,
            "title": name,
            "current_price": round(final_minor / 100.0, 2),
            "original_price": round(initial_minor / 100.0, 2),
            "discount_percent": discount,
            "currency": currency,
            "short_description": short_desc,
        }

    def search_game(
        self,
        title: str,
        country_code: str | None = None,
        include_usd: bool = True,
    ) -> SteamGamePrice | None:
        clean = (title or "").strip()
        if not clean:
            return None

        primary_cc = (country_code or self._default_country).upper()
        try:
            with httpx.Client(timeout=self._timeout, headers=self._headers) as client:
                primary = self._fetch_for_country(client, clean, primary_cc)
                if primary_cc == "US":
                    us_data = primary
                elif primary is None or include_usd:
                    us_data = self._fetch_for_country(client, clean, "US")
                else:
                    us_data = None

                chosen = primary or us_data
                if chosen is None:
                    return None

                return SteamGamePrice(
                    appid=chosen["appid"],
                    title=chosen["title"],
                    current_price=chosen["current_price"],
                    original_price=chosen["original_price"],
                    discount_percent=chosen["discount_percent"],
                    currency=chosen["currency"],
                    store_url=f"https://store.steampowered.com/app/{chosen['appid']}/",
                    short_description=chosen["short_description"],
                    current_price_usd=us_data["current_price"] if us_data else None,
                    original_price_usd=us_data["original_price"] if us_data else None,
                )
        except Exception as exc:
            logger.error(f"Ошибка Steam Store API для '{clean}': {type(exc).__name__}: {exc}")
            return None
