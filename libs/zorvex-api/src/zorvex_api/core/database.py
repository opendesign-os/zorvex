"""The database: a SQLAlchemy engine for Zorvex's tables, and the pool LangGraph's checkpointer and store share.

Both connect with psycopg, so libpq parses DATABASE_URI for each of them: multiple
hosts, sslmode, sslrootcert, target_session_attrs and the PG* environment variables
work as in libpq. Prepared statements are off, so PgBouncer in transaction mode works.
"""

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import cast

import structlog
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.store.base import BaseStore, TTLConfig
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph.store.postgres.base import PostgresIndexConfig
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from zorvex_api.config import CheckpointerConfig, StoreConfig, load_config
from zorvex_api.core import encryption
from zorvex_api.core.checkpointer import PostgresSaver
from zorvex_api.core.encryption import Cipher
from zorvex_api.settings import settings
from zorvex_api.utils.loader import open_object

# The pool LangGraph's checkpointer and store share: dict rows, as LangGraph reads them.
Pool = AsyncConnectionPool[AsyncConnection[DictRow]]

logger = structlog.get_logger(__name__)

# Items without a ttl never expire; those with one are hidden once expired and swept every 5 minutes.
_STORE_TTL_DEFAULTS: TTLConfig = {"refresh_on_read": True, "omit_expired": True, "sweep_interval_minutes": 5}


async def _connect() -> AsyncConnection:
    return await AsyncConnection.connect(settings.db.DATABASE_URI, prepare_threshold=None)


_TRY_SCHEMA_LOCK = "SELECT pg_try_advisory_xact_lock(hashtextextended('zorvex:' || coalesce(current_schema(), ''), 0))"
_SCHEMA_LOCK_POLL_SECONDS = 0.5


@asynccontextmanager
async def schema_lock() -> AsyncGenerator[None]:
    """Hold the schema's setup lock: instances starting together migrate and create LangGraph's tables in turn.

    Without it, instances starting on a new database create the same tables at once, and all but one fail.
    The advisory lock belongs to the connection's open transaction, so PgBouncer in transaction mode keeps
    it, and is keyed on the schema the search_path selects, so servers on other schemas do not wait.
    A waiter polls rather than blocks: a blocked statement holds a snapshot, which LangGraph's
    CREATE INDEX CONCURRENTLY, run by the lock's holder, would wait on for good. It gives up
    after STARTUP_TIMEOUT_SECONDS.
    """
    timeout = settings.app.STARTUP_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout
    async with await _connect() as conn:
        while not await _try_schema_lock(conn):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Another instance kept the database schema locked for {timeout:g}s")
            await conn.rollback()
            await asyncio.sleep(_SCHEMA_LOCK_POLL_SECONDS)
        yield
    # Leaving the connection ends its transaction, and the lock with it.


async def _try_schema_lock(conn: AsyncConnection) -> bool:
    row = await (await conn.execute(_TRY_SCHEMA_LOCK)).fetchone()
    return bool(row and row[0])


class DatabaseManager:
    """The engine of Zorvex's tables, and LangGraph's checkpointer and store.

    Both are the built-in Postgres ones, sharing one pool, unless zorvex.json names
    the project's own (``checkpointer.path``, ``store.path``).
    """

    def __init__(self) -> None:
        self.engine: AsyncEngine | None = None
        self.lg_pool: Pool | None = None
        self._checkpointer: BaseCheckpointSaver | None = None
        self._store: BaseStore | None = None
        self._stack = AsyncExitStack()

    async def initialize(self) -> None:
        """Initialize database connections and LangGraph components"""
        # Idempotency check: if already initialized, do nothing
        if self.engine:
            return

        try:
            await self._initialize_components()
        except BaseException:
            # BaseException so a cancelled startup also releases its pools before propagating.
            await self._release_after_failed_init()
            raise

    async def _release_after_failed_init(self) -> None:
        """Close whatever a failed initialize() opened, without masking the original error."""
        try:
            await self.close()
        except Exception:
            logger.exception("Cleanup after failed database initialization also failed")

    async def _initialize_components(self) -> None:
        self.engine = create_async_engine(
            "postgresql+psycopg://",
            async_creator=_connect,
            pool_size=settings.db.DATABASE_POOL_SIZE,
            max_overflow=0,
            pool_pre_ping=True,
        )

        # Opened explicitly: a pool opened in its constructor warns.
        pool = Pool(
            conninfo=settings.db.DATABASE_URI,
            min_size=1,
            max_size=settings.db.DATABASE_POOL_SIZE,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
            connection_class=AsyncConnection[DictRow],
            check=Pool.check_connection,
        )
        await pool.open()
        self.lg_pool = pool
        config = load_config()
        if config.encryption:
            cipher = await open_object(self._stack, config.encryption.path, Cipher, module_name="zorvex_encryption")
            encryption.use(cipher)
            self._stack.callback(encryption.use, None)
            logger.info("Encrypting data at rest", cipher=config.encryption.path)
        self._checkpointer = await self._open_checkpointer(config.checkpointer, pool)
        self._store = await self._open_store(config.store, pool)
        logger.info("Database and LangGraph components initialized")

    async def _open_checkpointer(self, config: CheckpointerConfig, pool: Pool) -> BaseCheckpointSaver:
        if config.path:
            saver = await open_object(self._stack, config.path, BaseCheckpointSaver, module_name="zorvex_checkpointer")
            logger.info("Using the project's checkpointer", path=config.path)
        else:
            saver = PostgresSaver(conn=pool, serde=config.serde.serializer())
            await saver.setup()
        if cipher := encryption.cipher():
            saver.serde = EncryptedSerializer(cipher, saver.serde)
        return saver

    async def _open_store(self, config: StoreConfig, pool: Pool) -> BaseStore:
        if config.path:
            store = await open_object(self._stack, config.path, BaseStore, module_name="zorvex_store")
            logger.info("Using the project's store", path=config.path)
            return store
        index = cast(PostgresIndexConfig, config.index.model_dump(exclude_none=True)) if config.index else None
        # Without a ttl config LangGraph neither hides nor deletes expired items, so the ttl
        # a put sets would never apply: TTL support is always on, tunable via store.ttl.
        ttl: TTLConfig = {**_STORE_TTL_DEFAULTS, **(config.ttl or {})}
        store = AsyncPostgresStore(conn=pool, index=index, ttl=ttl)
        await store.setup()
        await store.start_ttl_sweeper()
        self._stack.push_async_callback(store.stop_ttl_sweeper, timeout=5)
        if index:
            logger.info("Semantic store enabled", embed=index.get("embed"))
        return store

    async def close(self) -> None:
        """Close the project's components, the engine and the pool."""
        engine, pool, stack = self.engine, self.lg_pool, self._stack
        # Cleared up front so a failed close cannot leave initialize() short-circuiting on a stale engine.
        self.engine = None
        self.lg_pool = None
        self._checkpointer = None
        self._store = None
        self._stack = AsyncExitStack()
        try:
            await stack.aclose()
            if engine:
                await engine.dispose()
        finally:
            if pool:
                await pool.close()
        logger.info("Database connections closed")

    def get_checkpointer(self) -> BaseCheckpointSaver:
        """The checkpointer every graph saves its threads with."""
        if self._checkpointer is None:
            raise RuntimeError("Database not initialized")
        return self._checkpointer

    def get_store(self) -> BaseStore:
        """The store graphs and the Store API share."""
        if self._store is None:
            raise RuntimeError("Database not initialized")
        return self._store

    def get_pool(self) -> Pool:
        """The pool of the built-in checkpointer and store."""
        if self.lg_pool is None:
            raise RuntimeError("Database not initialized")
        return self.lg_pool

    def get_engine(self) -> AsyncEngine:
        """Get the SQLAlchemy engine for metadata tables"""
        if not self.engine:
            raise RuntimeError("Database not initialized")
        return self.engine


# Global database manager instance
db_manager = DatabaseManager()
