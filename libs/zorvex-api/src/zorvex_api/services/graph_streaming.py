"""A run's graph streamed in the Agent Server's run stream modes, as ``(mode, payload)`` events."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    BaseMessageChunk,
    ToolMessage,
    ToolMessageChunk,
    message_chunk_to_message,
)
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from zorvex_api.services.lifecycle import Lifecycle, LifecycleListener, merged


@dataclass(frozen=True)
class StreamPlan:
    """What a v1 run streams.

    *modes* are the run's stream modes, *subgraphs* adds its subgraphs' events.
    *answered* are the interrupts its command answers, announced before the graph
    starts. With *markers*, each root checkpoint is followed by a ``control`` event
    marking it, which a join from that checkpoint resumes after.
    """

    modes: frozenset[str]
    subgraphs: bool = False
    answered: list[str] | None = None
    markers: bool = False


async def stream_graph_events(
    graph: Any, input_data: Any, config: RunnableConfig, plan: StreamPlan, options: Mapping[str, Any]
) -> AsyncIterator[tuple[str, Any]]:
    """The run's events as *plan* has them, after a ``metadata`` event; *options* go to astream as they are.

    ``messages`` accumulates into ``messages/metadata``, ``messages/partial`` and
    ``messages/complete``; ``messages-tuple`` sends LangGraph's message tuples.
    Without ``updates``, an interrupt's update still comes, as ``values``.
    ``events`` adds astream_events' events. ``tools`` come in the shape the v1
    ``useStream`` hook reads, and ``lifecycle`` tells when each subgraph starts and
    ends. A subgraph's events carry ``|namespace`` after their mode.
    """
    run_id = str(config.get("configurable", {})["run_id"])
    attempt = config.get("metadata", {}).get("run_attempt", 1)
    requested, subgraphs, markers = plan.modes, plan.subgraphs, plan.markers
    modes = set(requested - {"events", "messages-tuple", "lifecycle"})
    if "messages-tuple" in requested:
        modes.add("messages")
    interrupts_only = "updates" not in modes
    modes.add("updates")
    if markers:
        modes.add("checkpoints")
    seen: dict[Any, Any] = {}
    tool_names: dict[str, str] = {}
    # A Command's first checkpoint keeps the id of the one it resumes but follows its update,
    # so a join after that marker would miss the update.
    skip_marker = [isinstance(input_data, Command)]

    def emit(chunk: Any) -> list[tuple[str, Any]]:
        if subgraphs and len(chunk) == 3:
            namespace, mode, data = chunk
        else:
            namespace, (mode, data) = (), chunk
        suffix = "".join(f"|{part}" for part in namespace)
        if mode == "checkpoints":
            out = [(mode + suffix, data)] if mode in requested else []
            if markers and not namespace:
                if skip_marker[0]:
                    skip_marker[0] = False
                elif checkpoint_id := _checkpoint_id(data):
                    out.append(("control", f"ckpt:{checkpoint_id}:{attempt}"))
            return out
        if mode == "debug" and data.get("type") == "checkpoint":
            data["payload"] = _debug(data.get("payload"))
        if mode == "messages":
            return _messages(data, suffix, tuples="messages-tuple" in requested, seen=seen)
        if mode == "tools":
            event = _hook_tool_event(data, tool_names)
            return [] if event is None else [(mode + suffix, event)]
        if mode in requested:
            return [(mode + suffix, data)]
        if mode == "updates" and interrupts_only and isinstance(data, dict) and data.get("__interrupt__"):
            return [("values" + suffix, data)]
        return []

    yield "metadata", {"run_id": run_id, "attempt": attempt}
    if plan.answered:
        yield "interrupts", {"run_id": run_id, "answered": plan.answered}

    lifecycle: asyncio.Queue[Lifecycle] | None = None
    if "lifecycle" in requested:
        lifecycle = asyncio.Queue()
        callbacks = config.get("callbacks") or []
        config = {**config, "callbacks": [*cast(list[Any], callbacks), LifecycleListener(lifecycle)]}

    if "events" in requested:
        events = graph.astream_events(
            input_data, config, version="v2", stream_mode=list(modes), subgraphs=subgraphs, **options
        )
        async with aclosing(events) as stream:
            async for event in stream if lifecycle is None else merged(stream, lifecycle):
                if isinstance(event, Lifecycle):
                    yield event.mode, event.data
                    continue
                if "langsmith:hidden" in (event.get("tags") or ()):
                    continue
                if event.get("event") == "on_chain_stream" and event.get("run_id") == run_id:
                    chunk = (event.get("data") or {}).get("chunk")
                    if chunk is None:
                        continue
                    for item in emit(chunk):
                        yield item
                yield "events", event
        return

    async with aclosing(
        graph.astream(input_data, config, stream_mode=list(modes), subgraphs=subgraphs, **options)
    ) as stream:
        async for chunk in stream if lifecycle is None else merged(stream, lifecycle):
            if isinstance(chunk, Lifecycle):
                yield chunk.mode, chunk.data
                continue
            for item in emit(chunk):
                yield item


def _checkpoint_id(payload: Any) -> str | None:
    """The id of the checkpoint a ``checkpoints`` event reports."""
    configurable = ((payload or {}).get("config") or {}).get("configurable") or {}
    return configurable.get("checkpoint_id")


# LangGraph's ``tools`` events as the v1 hook names them: (its event, the field it reads, the field it puts there).
_HOOK_TOOL_EVENTS = {
    "tool-started": ("on_tool_start", "input", "input"),
    "tool-output-delta": ("on_tool_event", "delta", "data"),
    "tool-finished": ("on_tool_end", "output", "output"),
}
# A tool's error text can carry secrets: it is hidden, as the run's own errors are.
_HIDDEN_ERROR = {"error": "Error", "message": "An internal error occurred"}


def _hook_tool_event(event: Any, names: dict[str, str]) -> dict[str, Any] | None:
    """A ``tools`` event in the v1 hook's shape, or None for one it would throw on.

    Only a start carries the tool's name, so *names* keeps it for the call's other events.
    """
    if not isinstance(event, dict):
        return None
    kind, call_id = event.get("event"), event.get("tool_call_id")
    if kind == "tool-error":
        return {"event": "on_tool_error", "toolCallId": call_id, "name": names.pop(call_id, ""), "error": _HIDDEN_ERROR}
    if kind not in _HOOK_TOOL_EVENTS:
        return None
    hook, source, target = _HOOK_TOOL_EVENTS[kind]
    if kind == "tool-started":
        names[call_id] = event.get("tool_name", "")
    name = names.pop(call_id, "") if kind == "tool-finished" else names.get(call_id, "")
    return {"event": hook, "toolCallId": call_id, "name": name, target: event.get(source)}


def _messages(chunk: Any, suffix: str, *, tuples: bool, seen: dict[Any, Any]) -> list[tuple[str, Any]]:
    """A ``messages`` chunk as the requested mode sends it."""
    if tuples:
        if isinstance(chunk, (tuple, list)) and len(chunk) == 2:
            message, metadata = chunk
            chunk = (_as_chunk(message), metadata)
        return [("messages" + suffix, chunk)]
    message, metadata = chunk
    events: list[tuple[str, Any]] = []
    if message.id in seen:
        seen[message.id] += message
    else:
        seen[message.id] = message
        events.append(("messages/metadata", {message.id: {"metadata": metadata}}))
    whole = message_chunk_to_message(seen[message.id])
    events.append(("messages/partial" if isinstance(message, BaseMessageChunk) else "messages/complete", [whole]))
    return events


def _as_chunk(message: BaseMessage) -> BaseMessage:
    """An AI or tool message as its chunk type, so ``messages-tuple`` always sends chunks."""
    if isinstance(message, (AIMessageChunk, ToolMessageChunk)):
        return message
    if isinstance(message, AIMessage):
        return AIMessageChunk(**message.model_dump(exclude={"type"}))
    if isinstance(message, ToolMessage):
        return ToolMessageChunk(**message.model_dump(exclude={"type"}))
    return message


def _debug(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """A debug checkpoint as the Agent Server sends it: with the checkpoint and parent checkpoint
    its configs point at, and tasks that name their subgraph's checkpoint instead of carrying its state."""
    if not payload:
        return None
    tasks = []
    for task in payload["tasks"]:
        state = task.get("state")
        configurable = state.get("configurable") if isinstance(state, dict) else None
        if configurable:
            task = {key: value for key, value in task.items() if key != "state"} | {"checkpoint": configurable}
        tasks.append(task)
    return {
        **payload,
        "checkpoint": _checkpoint(payload.get("config")),
        "parent_checkpoint": _checkpoint(payload.get("parent_config")),
        "tasks": tasks,
    }


def _checkpoint(config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The checkpoint a config points at; None without its thread and checkpoint ids."""
    configurable = (config or {}).get("configurable") or {}
    if not configurable.get("thread_id") or not configurable.get("checkpoint_id"):
        return None
    checkpoint = {"checkpoint_id": configurable["checkpoint_id"], "thread_id": configurable["thread_id"]}
    if "checkpoint_ns" in configurable:
        checkpoint["checkpoint_ns"] = configurable["checkpoint_ns"] or ""
    if "checkpoint_map" in configurable:
        checkpoint["checkpoint_map"] = configurable["checkpoint_map"]
    return checkpoint
