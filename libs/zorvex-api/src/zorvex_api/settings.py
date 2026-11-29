"""The server's settings, read from the environment once.

Only what differs between deployments is a setting: where the data lives, how much runs at
once, limits and secrets. The server's own timings are constants beside the code using them.
"""

import base64
import binascii
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

UpperStr = Annotated[str, BeforeValidator(lambda value: value.strip().upper() if isinstance(value, str) else value)]


class EnvBase(BaseSettings):
    """Settings read from the environment; other variables are ignored."""

    model_config = SettingsConfigDict(extra="ignore")


class AppSettings(EnvBase):
    # The zorvex.json to load; relative paths inside it resolve against its directory.
    ZORVEX_CONFIG: str = "zorvex.json"
    # The deployment's public base URL, under the Agent Server's name: agent cards send clients there and
    # the OpenAPI document lists it as the server. Unset, each request's own URL serves.
    LANGGRAPH_API_URL: str | None = None
    # Bytes one thread history response may hold, as the Agent Server counts them; 0 for no limit.
    LANGGRAPH_THREAD_HISTORY_MAX_STATE_BYTES: int = Field(default=0, ge=0)
    # Request bodies above it are refused with 413; 0 for no limit.
    HTTP_MAX_REQUEST_BODY_BYTES: int = Field(default=300 * 1024 * 1024, ge=0)
    # Migrate the database as the server starts; with false, the server waits for `zorvex db upgrade`.
    RUN_MIGRATIONS_ON_STARTUP: bool = True
    # The longest startup waits on the database schema: another instance migrating it, or `zorvex db upgrade`.
    STARTUP_TIMEOUT_SECONDS: float = Field(default=270, gt=0)
    LOG_FORMAT: Literal["console", "json"] = "console"
    LOG_LEVEL: UpperStr = "INFO"


class DatabaseSettings(EnvBase):
    """PostgreSQL.

    DATABASE_URI is a libpq connection URL (postgresql://user:password@host:5432/db,
    password URL-encoded), which libpq parses for every connection: multiple hosts,
    sslmode, sslrootcert, target_session_attrs and the PG* environment variables work.
    """

    DATABASE_URI: str = "postgresql://postgres:postgres@localhost:5432/zorvex"
    # Connections each of the server's two pools may open: its own tables', LangGraph's checkpointer and store's.
    DATABASE_POOL_SIZE: int = Field(default=20, gt=0)


class RedisSettings(EnvBase):
    """Redis, which turns on the multi-instance mode.

    With REDIS_URI set, SSE streaming goes through Redis pub/sub and background
    runs through the worker job queue with lease-based crash recovery; unset,
    both stay in process. Connection options redis-py reads from the URL
    (max_connections, health_check_interval, socket_timeout, ...) apply.
    """

    REDIS_URI: str | None = None
    # Prefix of every Redis key and channel Zorvex uses.
    REDIS_KEY_PREFIX: str = "zorvex:"

    @property
    def enabled(self) -> bool:
        return self.REDIS_URI is not None

    @property
    def channel_prefix(self) -> str:
        """Prefix of run event channels and their replay, counter and done keys."""
        return f"{self.REDIS_KEY_PREFIX}run:"

    @property
    def queue_key(self) -> str:
        """The worker job queue: a Redis sorted set of run_ids (services/job_queue.py)."""
        return f"{self.REDIS_KEY_PREFIX}queue"


class WorkerSettings(EnvBase):
    """The workers that execute runs, in Redis mode.

    Each of an instance's WORKER_COUNT loops takes runs from the Redis queue, by
    priority, and executes up to N_JOBS_PER_WORKER of them at once. WORKER_COUNT=0
    serves the API only: the workers of other instances run its runs.
    """

    WORKER_COUNT: int = Field(default=3, ge=0)
    N_JOBS_PER_WORKER: int = Field(default=10, ge=1)
    # Seconds a stopping worker waits for its runs to reach a step boundary before it requeues them.
    WORKER_DRAIN_TIMEOUT: float = Field(default=30, ge=0)
    BG_JOB_TIMEOUT_SECS: int = Field(default=3600, gt=0)
    # Times a run whose worker died is tried again before it fails.
    BG_JOB_MAX_RETRIES: int = Field(default=3, ge=0)
    # A worker renews its runs' leases every third of it, and the reaper looks for expired
    # ones every half: a run whose worker died is picked up again within about 1.5 leases.
    LEASE_DURATION_SECONDS: int = Field(default=30, gt=0)

    @property
    def heartbeat_interval_seconds(self) -> float:
        return self.LEASE_DURATION_SECONDS / 3

    @property
    def reaper_interval_seconds(self) -> float:
        return self.LEASE_DURATION_SECONDS / 2


class CronSettings(EnvBase):
    # Crons one user may own; 0 for no limit.
    CRON_MAX_PER_USER: int = Field(default=100, ge=0)
    # Allow 6-field (seconds-first) schedules: sub-minute crons multiply the scheduler's load.
    CRON_ALLOW_SECONDS_SCHEDULE: bool = False
    # Bytes a cron's run (input, config, context, checkpoint and metadata) may take.
    CRON_MAX_PAYLOAD_BYTES: int = Field(default=64 * 1024, gt=0)


WEBHOOK_SECRET_PREFIX = "whsec_"  # nosec B105  # the key format's prefix, not a key


def _tool_names(value: str) -> frozenset[str]:
    return frozenset(name.strip() for name in value.split(",") if name.strip())


class A2ASettings(EnvBase):
    """The A2A endpoint's settings, named as the Agent Server names them."""

    # The assistant /.well-known/agent-card.json describes when the request names none.
    DEFAULT_A2A_ASSISTANT_ID: str | None = None
    # A2UI for every assistant whose metadata.a2a.a2ui does not say otherwise.
    A2A_A2UI_ENABLED: bool = False
    # Comma-separated tools whose results are A2UI messages, published as A2UI parts where A2UI is negotiated.
    A2A_A2UI_TOOL_CALL_RESULTS: str = ""
    # Comma-separated tools whose results tasks show; unset shows every tool's, empty none.
    A2A_ALLOWED_TOOL_CALL_RESULTS: str | None = None

    @property
    def a2ui_tool_call_results(self) -> frozenset[str]:
        return _tool_names(self.A2A_A2UI_TOOL_CALL_RESULTS)

    @property
    def allowed_tool_call_results(self) -> frozenset[str] | None:
        """The tools whose results show, or None for all."""
        if self.A2A_ALLOWED_TOOL_CALL_RESULTS is None:
            return None
        return _tool_names(self.A2A_ALLOWED_TOOL_CALL_RESULTS)


class WebhookSettings(EnvBase):
    """Outbound webhook signing.

    ZORVEX_WEBHOOK_SECRET signs every delivery the Standard Webhooks way, so a
    receiver can tell a real callback from anyone who learned the URL. Unset
    leaves deliveries unsigned. Which URLs the server agrees to call is the
    ``webhooks`` block of zorvex.json (services.webhook_policy), not an env var.
    """

    ZORVEX_WEBHOOK_SECRET: SecretStr | None = None

    @model_validator(mode="after")
    def _check_secret(self) -> "WebhookSettings":
        # A whsec_ key that does not decode would fail every delivery, so it fails the boot instead.
        secret = self.ZORVEX_WEBHOOK_SECRET.get_secret_value() if self.ZORVEX_WEBHOOK_SECRET else None
        if secret and secret.startswith(WEBHOOK_SECRET_PREFIX):
            try:
                key = base64.b64decode(secret.removeprefix(WEBHOOK_SECRET_PREFIX))
            except binascii.Error:
                raise ValueError(
                    f"ZORVEX_WEBHOOK_SECRET is not valid base64 behind its {WEBHOOK_SECRET_PREFIX} prefix"
                ) from None
            if not key:
                raise ValueError(f"ZORVEX_WEBHOOK_SECRET has no key behind its {WEBHOOK_SECRET_PREFIX} prefix")
        return self


class EncryptionSettings(EnvBase):
    """The keys of the built-in cipher, ``zorvex_api.core.encryption:aes_gcm``.

    ``id:base64-key`` pairs, comma-separated, each key 16, 24 or 32 bytes; the first seals new data.
    """

    ZORVEX_ENCRYPTION_KEYS: SecretStr | None = None


class Settings:
    """Every settings group, read once."""

    def __init__(self) -> None:
        self.app = AppSettings()
        self.db = DatabaseSettings()
        self.redis = RedisSettings()
        self.worker = WorkerSettings()
        self.cron = CronSettings()
        self.webhook = WebhookSettings()
        self.a2a = A2ASettings()
        self.encryption = EncryptionSettings()
        if self.worker.WORKER_COUNT == 0 and not self.redis.enabled:
            raise ValueError("WORKER_COUNT=0 serves the API only and needs REDIS_URI: other instances run its runs")


settings = Settings()
