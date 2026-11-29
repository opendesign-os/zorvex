"""A run's events as its SSE streams send them, and the ends of its stream: completed, failed, cancelled."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import structlog
from langgraph.errors import EmptyInputError, GraphBubbleUp, InvalidUpdateError, TaskNotFound, UnknownInterruptError
from sse_starlette import ServerSentEvent
from starlette.exceptions import HTTPException

from zorvex_api.core import sse
from zorvex_api.models import Run
from zorvex_api.models.enums import TERMINAL_RUN_STATUSES
from zorvex_api.services.base_broker import UNRESUMABLE_RETENTION_SECONDS, event_sequence, is_end
from zorvex_api.services.broker import broker_manager, live_events

logger = structlog.getLogger(__name__)

# Exceptions whose message an error event carries, as the Agent Server's does: Python's
# and LangGraph's own, whose text describes the graph rather than the server, and HTTP errors.
_SAFE_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    RuntimeError,
    RecursionError,
    TimeoutError,
    InvalidUpdateError,
    GraphBubbleUp,
    EmptyInputError,
    TaskNotFound,
    HTTPException,
)

# Sent whatever modes a join asks for: the run's start, its end, its error, and
# the feedback URLs its creator asked for with feedback_keys.
_CONTROL_MODES = frozenset({"metadata", "end", "error", "feedback"})
# Stored with the run's events but never sent on its run streams: checkpoint markers, which
# a join from a checkpoint resumes after, and the interrupts the run answers, for thread streams.
_UNSENT_MODES = frozenset({"control", "interrupts"})
CHECKPOINT_MARKER = "ckpt:"
# A conversation's subagents are the subgraphs its ``tools`` node runs.
_SUBAGENT_NODE = "tools"
_MAX_NAMESPACES = 32
_MESSAGES = frozenset({"messages", "messages-tuple"})

Namespace = tuple[str, ...]


def error_event(exc: BaseException) -> dict[str, Any]:
    """The ``error`` event a run that raised *exc* ends with: its type, and its message when that is safe to show.

    An answer strict resume refused describes the client's own resume, so it goes in full.
    """
    if isinstance(exc, UnknownInterruptError):
        return {
            "error": "UnknownInterruptError",
            "message": str(exc),
            "reason": exc.reason,
            "interrupt_ids": list(exc.interrupt_ids),
            "pending_ids": list(exc.pending_ids),
        }
    message = str(exc) if isinstance(exc, _SAFE_ERRORS) else "An internal error occurred"
    return {"error": type(exc).__name__, "message": message}


def parse_namespaces(values: Sequence[str] | None) -> tuple[Namespace, ...] | None:
    """The conversations of ``namespace`` params: ``|``-joined, "" for the root; None for all; 422 if invalid."""
    if not values:
        return None
    unique = list(dict.fromkeys(values))
    if len(unique) > _MAX_NAMESPACES:
        raise HTTPException(422, f"At most {_MAX_NAMESPACES} namespace values are allowed")
    if any(value and "" in value.split("|") for value in unique):
        raise HTTPException(422, "Invalid namespace: it has an empty segment")
    return tuple(tuple(value.split("|")) if value else () for value in unique)


@dataclass(frozen=True)
class Join:
    """How a client follows a run's stream: where it starts, and the events it keeps.

    It starts after *last_event_id*; without a real one (absent, ``-`` or ``-1``), after
    the run's marker of *checkpoint_id*, the attempt's ``metadata`` event first. It keeps
    the run's *modes* and *namespaces*' conversations, all of them when None.

    A conversation is an agent's, the root graph's or a subagent's: its own events and its
    subgraphs', without those of the subagents it starts (the subgraphs its ``tools`` node
    runs) save their ``lifecycle``. Events about the whole run always pass, and those of
    modes without a namespace (``events``, ``messages/*``) go with the root's.
    """

    last_event_id: str | None = None
    checkpoint_id: str | None = None
    modes: frozenset[str] | None = None
    namespaces: tuple[Namespace, ...] | None = None

    @property
    def from_checkpoint(self) -> bool:
        return self.checkpoint_id is not None and self.last_event_id in (None, "-", "-1")

    @property
    def query(self) -> str:
        """The query a reconnect keeps: the namespaces."""
        if not self.namespaces:
            return ""
        return "?" + urlencode([("namespace", "|".join(ns)) for ns in self.namespaces])

    def keeps(self, event: tuple[str, Any]) -> bool:
        """Whether the join sends *event*."""
        mode = event[0]
        if mode in _UNSENT_MODES:
            return False
        base, _, rest = mode.partition("|")
        if base in _CONTROL_MODES:
            return True
        return self._keeps_mode(base) and self._keeps_namespace(base, tuple(rest.split("|")) if rest else ())

    def _keeps_mode(self, base: str) -> bool:
        # ``messages`` and ``messages-tuple`` take every ``messages*`` event.
        modes = self.modes
        return modes is None or base in modes or (base.startswith("messages") and not modes.isdisjoint(_MESSAGES))

    def _keeps_namespace(self, base: str, ns: Namespace) -> bool:
        if self.namespaces is None:
            return True
        return any(
            ns[: len(wanted)] == wanted
            and (base == "lifecycle" or not any(part.partition(":")[0] == _SUBAGENT_NODE for part in ns[len(wanted) :]))
            for wanted in self.namespaces
        )


def _checkpoint_marker(events: list[tuple[str, Any]], checkpoint_id: str) -> tuple[int, tuple[str, Any] | None] | None:
    """Where the run marked *checkpoint_id* among *events*, and the ``metadata`` event of that attempt; None unmarked."""
    prefix = f"{CHECKPOINT_MARKER}{checkpoint_id}:"
    metadata: tuple[str, Any] | None = None
    found: tuple[int, tuple[str, Any] | None] | None = None
    for index, (_, event) in enumerate(events):
        if event[0] == "metadata":
            metadata = events[index]
        elif event[0] == "control" and isinstance(event[1], str) and event[1].startswith(prefix):
            found = (index, metadata)
    return found


def to_sse(event_id: str, event: tuple[str, Any]) -> ServerSentEvent:
    """The SSE event for a broker event."""
    mode, payload = event
    return sse.event(mode, payload, event_id)


async def stream_run(run: Run, join: Join = Join()) -> AsyncGenerator[ServerSentEvent]:
    """The run's events as *join* follows them, stored then live, to its end.

    A client that goes cancels the run, or not, at the transport (``sse.response``'s close handler).
    """
    run_id = run.run_id
    try:
        # Stored events first, read without registering a broker for a run that may be long gone.
        if join.from_checkpoint and join.checkpoint_id:
            stored, last_sent = await broker_manager.replay(run_id, None), 0
            if found := _checkpoint_marker(stored, join.checkpoint_id):
                index, metadata = found
                stored, last_sent = stored[index + 1 :], event_sequence(stored[index][0])
                if metadata is not None:
                    yield to_sse(*metadata)
        else:
            stored = await broker_manager.replay(run_id, join.last_event_id)
            last_sent = event_sequence(join.last_event_id) if join.last_event_id else 0
        for event_id, event in stored:
            last_sent = max(last_sent, event_sequence(event_id))
            if join.keeps(event):
                yield to_sse(event_id, event)
            if is_end(event):
                return

        # A run recorded as ended has its end stored, or on its way for a moment.
        ended = run.status in TERMINAL_RUN_STATUSES
        async for event_id, event in live_events(run_id, ended_at=run.updated_at if ended else None):
            if event_sequence(event_id) <= last_sent:
                continue
            last_sent = event_sequence(event_id)
            if join.keeps(event):
                yield to_sse(event_id, event)
            if is_end(event):
                return

        # An ended run whose end did not come has no events left to send: they are
        # no longer kept, or never were (stream_resumable). Its end is all there is.
        if ended:
            yield sse.event("end", {"run_id": run_id, "status": run.status})
    except asyncio.CancelledError:
        raise
    except Exception as e:
        # A 500 cannot go out mid-stream; the stream ends with an error event instead,
        # without the exception's text, which can name paths and internal ids.
        logger.exception("stream execution failed", run_id=run_id)
        yield sse.event("error", {"error": type(e).__name__, "message": "execution failed"})


async def end_run(run_id: str, status: str, error: dict[str, str] | None = None) -> None:
    """End the run's stream (its *error* first, for a failed or cancelled run) and release its broker here."""
    await broker_manager.end_stream(run_id, status, error)
    broker_manager.cleanup_broker(run_id)


async def cancel_run(run_id: str, *, end_error: dict[str, str] | None) -> None:
    """Stop the run's task wherever it executes; with *end_error* (``cancelled_error``), end its stream too.

    A broker that cannot be reached leaves the run to its worker's own cancel check.
    """
    try:
        await broker_manager.request_cancel(run_id, end_error=end_error)
    except Exception:
        logger.exception("Could not cancel the run's task", run_id=run_id)


async def cleanup_run(run_id: str, *, resumable: bool) -> None:
    """Release the run's broker once it has ended; a run without stream_resumable keeps its events briefly."""
    if not resumable:
        await broker_manager.retain(run_id, UNRESUMABLE_RETENTION_SECONDS)
    broker_manager.cleanup_broker(run_id)
