from contextlib import contextmanager
from datetime import datetime

import psycopg
from loguru import logger
from psycopg.rows import dict_row

from src.domain.models import DiscountAlertEvent, WishlistItem

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS wishlist_alerts (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL DEFAULT 'default',
    game_title VARCHAR(255) NOT NULL,
    steam_appid INTEGER,
    target_price DOUBLE PRECISION NOT NULL CHECK (target_price >= 0),
    last_checked_price DOUBLE PRECISION,
    currency VARCHAR(8) NOT NULL DEFAULT 'RUB',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, game_title)
);

CREATE TABLE IF NOT EXISTS discount_notifications (
    id SERIAL PRIMARY KEY,
    wishlist_id INTEGER NOT NULL REFERENCES wishlist_alerts(id) ON DELETE CASCADE,
    observed_price DOUBLE PRECISION NOT NULL,
    currency VARCHAR(8) NOT NULL DEFAULT 'RUB',
    discount_percent INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'wishlist_alerts' AND column_name = 'target_price_usd'
    ) THEN
        ALTER TABLE wishlist_alerts RENAME COLUMN target_price_usd TO target_price;
    END IF;
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'wishlist_alerts' AND column_name = 'last_checked_price_usd'
    ) THEN
        ALTER TABLE wishlist_alerts RENAME COLUMN last_checked_price_usd TO last_checked_price;
    END IF;
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'discount_notifications' AND column_name = 'observed_price_usd'
    ) THEN
        ALTER TABLE discount_notifications RENAME COLUMN observed_price_usd TO observed_price;
    END IF;
END $$;

ALTER TABLE wishlist_alerts
    ADD COLUMN IF NOT EXISTS currency VARCHAR(8) NOT NULL DEFAULT 'RUB';

ALTER TABLE discount_notifications
    ADD COLUMN IF NOT EXISTS currency VARCHAR(8) NOT NULL DEFAULT 'RUB';
"""


class PostgresWishlistRepository:
    """Репозиторий таблиц wishlist_alerts и discount_notifications в PostgreSQL 16."""

    def __init__(self, dsn: str):
        self._dsn = dsn

    @contextmanager
    def _conn(self):
        with psycopg.connect(self._dsn, row_factory=dict_row, autocommit=True) as conn:
            yield conn

    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(SCHEMA_SQL)
        logger.info("Схема PostgreSQL (wishlist_alerts, discount_notifications) готова.")

    def ping(self) -> bool:
        try:
            with self._conn() as conn:
                row = conn.execute("SELECT 1 AS ok").fetchone()
                return bool(row and row["ok"] == 1)
        except Exception:
            return False

    def upsert_item(
        self,
        user_id: str,
        game_title: str,
        target_price: float,
        currency: str = "RUB",
        steam_appid: int | None = None,
        last_checked_price: float | None = None,
    ) -> WishlistItem:
        sql = """
        INSERT INTO wishlist_alerts (
            user_id, game_title, steam_appid, target_price, last_checked_price, currency
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (user_id, game_title)
        DO UPDATE SET
            target_price = EXCLUDED.target_price,
            currency = EXCLUDED.currency,
            steam_appid = COALESCE(EXCLUDED.steam_appid, wishlist_alerts.steam_appid),
            last_checked_price = COALESCE(EXCLUDED.last_checked_price, wishlist_alerts.last_checked_price)
        RETURNING id, user_id, game_title, steam_appid, target_price, last_checked_price, currency, created_at;
        """
        with self._conn() as conn:
            row = conn.execute(
                sql,
                (user_id, game_title.strip(), steam_appid, float(target_price), last_checked_price, currency),
            ).fetchone()
        return self._to_model(row)

    def list_items(self, user_id: str = "default") -> list[WishlistItem]:
        sql = """
        SELECT id, user_id, game_title, steam_appid, target_price, last_checked_price, currency, created_at
        FROM wishlist_alerts
        WHERE user_id = %s
        ORDER BY created_at DESC, id DESC;
        """
        with self._conn() as conn:
            rows = conn.execute(sql, (user_id,)).fetchall()
        return [self._to_model(r) for r in rows]

    def delete_item(self, user_id: str, game_title: str) -> bool:
        sql = "DELETE FROM wishlist_alerts WHERE user_id = %s AND LOWER(game_title) = LOWER(%s);"
        with self._conn() as conn:
            cur = conn.execute(sql, (user_id, game_title.strip()))
            return cur.rowcount > 0

    def update_last_price(
        self,
        wishlist_id: int,
        price: float,
        currency: str | None = None,
        steam_appid: int | None = None,
    ) -> None:
        sql = """
        UPDATE wishlist_alerts
        SET last_checked_price = %s,
            currency = COALESCE(%s, currency),
            steam_appid = COALESCE(%s, steam_appid)
        WHERE id = %s;
        """
        with self._conn() as conn:
            conn.execute(sql, (float(price), currency, steam_appid, wishlist_id))

    def log_notification(self, event: DiscountAlertEvent) -> int:
        sql = """
        INSERT INTO discount_notifications (wishlist_id, observed_price, currency, discount_percent, message)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id;
        """
        with self._conn() as conn:
            row = conn.execute(
                sql,
                (event.wishlist_id, event.current_price, event.currency, event.discount_percent, event.message),
            ).fetchone()
        return int(row["id"])

    def list_recent_notifications(self, limit: int = 20) -> list[dict]:
        sql = """
        SELECT n.id, w.game_title, w.target_price,
               n.observed_price, n.currency,
               n.discount_percent, n.message, n.created_at
        FROM discount_notifications n
        JOIN wishlist_alerts w ON w.id = n.wishlist_id
        ORDER BY n.created_at DESC
        LIMIT %s;
        """
        with self._conn() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [
            {
                **r,
                "created_at": r["created_at"].isoformat() if isinstance(r["created_at"], datetime) else str(r["created_at"]),
            }
            for r in rows
        ]

    @staticmethod
    def _to_model(row: dict) -> WishlistItem:
        return WishlistItem(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            game_title=str(row["game_title"]),
            steam_appid=row["steam_appid"],
            target_price=float(row["target_price"]),
            last_checked_price=float(row["last_checked_price"]) if row["last_checked_price"] is not None else None,
            currency=str(row.get("currency") or "RUB"),
            created_at=row["created_at"],
        )
