from langgraph.checkpoint.postgres import PostgresSaver
from loguru import logger
from psycopg_pool import ConnectionPool


class PostgresCheckpointerManager:
    """Управляет пулом соединений и PostgresSaver (langgraph-checkpoint-postgres)."""

    def __init__(self, dsn: str):
        self._dsn = dsn
        self._pool: ConnectionPool | None = None
        self._saver: PostgresSaver | None = None

    def start(self) -> PostgresSaver:
        if self._saver is None:
            self._pool = ConnectionPool(
                conninfo=self._dsn,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": 0},
            )
            self._saver = PostgresSaver(self._pool)
            self._saver.setup()
            logger.info("LangGraph PostgresSaver checkpointer инициализирован (PostgreSQL 16).")
        return self._saver

    @property
    def saver(self) -> PostgresSaver:
        if self._saver is None:
            return self.start()
        return self._saver

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            self._saver = None
            logger.info("Пул соединений PostgresSaver закрыт.")
