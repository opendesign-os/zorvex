"""``lifecycle`` events of v1 runs: when each subgraph of a run starts, and how it ends.

A subgraph runs in the namespace ``<node>:<task_id>`` of the task that calls it. It
starts with the first chain that runs in that namespace and ends with that task, so the
chain callbacks every task fires tell both, with or without ``stream_subgraphs``.
"""

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator
from typing import Any, NamedTuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.constants import TAG_HIDDEN
from langgraph.errors import GraphBubbleUp, ParentCommand

from zorvex_api.services.streaming_service import error_event

_PUSH = "__pregel_push"
_DONE = object()


class Lifecycle(NamedTuple):
    """A ``lifecycle|<namespace>`` event."""

    mode: str
    data: dict[str, Any]


def _graph_namespace(metadata: dict[str, Any]) -> tuple[str, ...]:
    """The namespace of the graph a task's chain runs in.

    Its checkpoint namespace without the task's own segment, nor one per enclosing
    ``@task`` call, which nests under its caller's, nor the ``|<n>`` LangGraph adds
    when a task runs a subgraph again.
    """
    ns = tuple(metadata["langgraph_checkpoint_ns"].split("|"))
    path = metadata.get("langgraph_path", ())
    drop = 1
    while len(path) == 4 and path[0] == _PUSH and path[-1] is True:
        drop += 1
        path = path[1]
    ns = ns[:-drop]
    while ns and ns[-1].isdigit():
        ns = ns[:-1]
    return ns


def _task_id(ns: tuple[str, ...]) -> str:
    """The task a namespace runs in; "" for the root."""
    return ns[-1].rpartition(":")[2] if ns and ":" in ns[-1] else ""


def _tool_call_id(task_input: Any) -> str | None:
    """The id of the one tool call a task runs: ``[tool_call]`` (create_agent) or ``{"tool_call": ...}`` (ToolNode)."""
    if isinstance(task_input, dict):
        task_input = [task_input.get("tool_call")]
    if not isinstance(task_input, list) or len(task_input) != 1:
        return None
    call = task_input[0]
    if isinstance(call, dict) and "name" in call and "args" in call and isinstance(call.get("id"), str):
        return call["id"]
    return None


class LifecycleListener(BaseCallbackHandler):
    """Puts a run's lifecycle events on *events* as its subgraphs start and end, from any thread."""

    run_inline = True
    ignore_llm = True
    ignore_chat_model = True
    ignore_retriever = True
    ignore_agent = True
    ignore_custom_event = True

    def __init__(self, events: "asyncio.Queue[Lifecycle]") -> None:
        self._events = events
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._task_by_run: dict[UUID, str] = {}
        self._tasks: set[str] = set()
        self._tool_calls: dict[str, str] = {}
        self._open: dict[str, tuple[str, ...]] = {}

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not metadata or "langgraph_checkpoint_ns" not in metadata or (tags and TAG_HIDDEN in tags):
            return
        task_id = metadata["langgraph_checkpoint_ns"].rpartition(":")[2]
        ns = _graph_namespace(metadata)
        with self._lock:
            # A task's own chain is the outermost one named after its node.
            if kwargs.get("name") == metadata.get("langgraph_node") and task_id not in self._tasks:
                self._tasks.add(task_id)
                self._task_by_run[run_id] = task_id
                if call := _tool_call_id(inputs):
                    self._tool_calls[task_id] = call
            parent = _task_id(ns)
            if not parent or parent in self._open:
                return
            self._open[parent] = ns
            event = self._event(ns, parent, {"event": "started"})
        self._put(event)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, {"event": "completed"})

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if isinstance(error, ParentCommand):
            self._end(run_id, {"event": "completed"})
        elif isinstance(error, GraphBubbleUp):
            self._end(run_id, {"event": "interrupted"})
        else:
            self._end(run_id, {"event": "failed", "error": error_event(error)})

    def _end(self, run_id: UUID, outcome: dict[str, Any]) -> None:
        with self._lock:
            task_id = self._task_by_run.pop(run_id, None)
            if task_id is None:
                return
            self._tasks.discard(task_id)
            ns = self._open.pop(task_id, None)
            event = None if ns is None else self._event(ns, task_id, outcome)
            self._tool_calls.pop(task_id, None)
        if event is not None:
            self._put(event)

    def _event(self, ns: tuple[str, ...], task_id: str, data: dict[str, Any]) -> Lifecycle:
        call = self._tool_calls.get(task_id)
        return Lifecycle(
            f"lifecycle|{'|'.join(ns)}", {**data, "namespace": list(ns), **({"tool_call_id": call} if call else {})}
        )

    def _put(self, event: Lifecycle) -> None:
        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._events.put_nowait(event)
        else:
            self._loop.call_soon_threadsafe(self._events.put_nowait, event)


async def merged(stream: AsyncIterator[Any], events: "asyncio.Queue[Lifecycle]") -> AsyncIterator[Any]:
    """*stream*'s items, and *events*' as they come: a subgraph can run for minutes before its next item.

    Waiting on an event never cancels the pending item, which would cancel the graph.
    """
    item = asyncio.ensure_future(anext(stream, _DONE))
    try:
        while True:
            event = asyncio.ensure_future(events.get())
            try:
                await asyncio.wait((item, event), return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not event.done():
                    event.cancel()
            if event.done() and not event.cancelled():
                yield event.result()
                continue
            value = item.result()
            if value is _DONE:
                while not events.empty():
                    yield events.get_nowait()
                return
            yield value
            item = asyncio.ensure_future(anext(stream, _DONE))
    finally:
        if not item.done():
            item.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await item
