import copy
import re
from collections.abc import Sequence
from typing import Any

import structlog
from langgraph.types import Command, Send

logger = structlog.getLogger(__name__)

# A body-supplied thread_id overrides the route-verified one (the checkpointer
# keys on thread_id alone), so the server pins these instead of trusting them.
SERVER_PINNED_CONFIG_KEYS: frozenset[str] = frozenset({"thread_id", "run_id", "graph_id", "assistant_id"})
# Server markers a run's configurable carries, as on the Agent Server: that it mirrors the context it was
# given, that it streams the v2 protocol, the LangSmith project and example it is also traced to.
CONTEXT_PROVIDED = "__context_provided__"
EVENT_STREAMING_V2 = "__event_streaming_v2"
LANGSMITH_PROJECT = "__langsmith_project__"
LANGSMITH_ADDRESS = "__langsmith_address__"
LANGSMITH_EXAMPLE_ID = "__langsmith_example_id__"
# LangGraph's strict resume switch: only the run's own strict_resume turns it on.
STRICT_RESUME = "__pregel_strict_resume"
# LangGraph's interrupt ids (xxh3-128 hexdigests): a resume map answers interrupts by id only when every key is one.
INTERRUPT_ID = re.compile(r"[0-9a-f]{32}")
# The cron that started a run, in its configurable as on the Agent Server.
CRON_ID = "cron_id"
# The W3C trace context of the request that created a run, as the Agent Server hands it to its worker.
OTEL_TRACEPARENT = "__otel_traceparent__"
OTEL_TRACESTATE = "__otel_tracestate__"
# Configurable keys only the server sets: a client's, from the body, its context or a header, are dropped.
SERVER_KEYS = frozenset(
    {
        CONTEXT_PROVIDED,
        EVENT_STREAMING_V2,
        LANGSMITH_PROJECT,
        LANGSMITH_ADDRESS,
        LANGSMITH_EXAMPLE_ID,
        STRICT_RESUME,
        CRON_ID,
        OTEL_TRACEPARENT,
        OTEL_TRACESTATE,
    }
)


def answered_interrupts(command: dict[str, Any] | None) -> list[str] | None:
    """The interrupt ids a command's resume answers one by one, sorted; None for a resume LangGraph takes whole."""
    resume = (command or {}).get("resume")
    if isinstance(resume, dict) and resume and all(INTERRUPT_ID.fullmatch(str(key)) for key in resume):
        return sorted(resume)
    return None


def stream_modes(stream_mode: str | Sequence[str] | None) -> list[str]:
    """A run's ``stream_mode`` as a list: one mode, several, or none."""
    if stream_mode is None:
        return []
    return [stream_mode] if isinstance(stream_mode, str) else list(stream_mode)


def strip_pinned_config_keys(client_config: dict[str, Any]) -> dict[str, Any]:
    """Drop server-authoritative identity keys from a client-supplied config dict."""
    return {k: v for k, v in client_config.items() if k not in SERVER_PINNED_CONFIG_KEYS}


def map_command_to_langgraph(cmd: dict[str, Any]) -> Command:
    """Convert an API command dict to a LangGraph Command object."""
    goto = cmd.get("goto")
    if goto is not None and not isinstance(goto, list):
        goto = [goto]

    cmd_update = cmd.get("update")
    if isinstance(cmd_update, (tuple, list)) and all(
        isinstance(t, (tuple, list)) and len(t) == 2 and isinstance(t[0], str) for t in cmd_update
    ):
        cmd_update = [tuple(t) for t in cmd_update]

    return Command(
        update=cmd_update,
        goto=([it if isinstance(it, str) else Send(it["node"], it.get("input")) for it in goto] if goto else None),
        resume=cmd.get("resume"),
    )


def merge_jsonb(*objects: dict | None) -> dict:
    """The objects merged, later keys winning, as PostgreSQL's ``||`` merges JSONB; each copied deep."""
    result = {}
    for obj in objects:
        if obj is not None:
            result.update(copy.deepcopy(obj))
    return result


def _configurable(config: dict[str, Any] | None) -> dict[str, Any] | None:
    value = (config or {}).get("configurable")
    return value if isinstance(value, dict) else None


def merge_run_config(assistant_config: dict[str, Any] | None, run_config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge a run's config over the assistant's.

    The top level follows PostgreSQL's JSONB ``||``: a key the run sets replaces
    the assistant's. ``configurable`` is merged one level deeper instead, the way
    LangChain's own ``merge_configs`` does it — replacing it wholesale would mean
    a run that pins one configurable key silently drops the model, and everything
    else the assistant had set alongside it.
    """
    merged = merge_jsonb(assistant_config, run_config)
    configurable = merge_jsonb(_configurable(assistant_config), _configurable(run_config))
    if configurable:
        merged["configurable"] = configurable
    return merged


async def _filter_context_by_schema(context: dict[str, Any], context_schema: dict | None) -> dict[str, Any]:
    """Filter context parameters based on the context schema."""
    if not context_schema or not context:
        return context

    # Extract valid properties from the schema
    properties = context_schema.get("properties", {})
    if not properties:
        return context

    filtered_context = {key: value for key, value in context.items() if key in properties}
    dropped = sorted(set(context) - set(filtered_context))
    if dropped:
        # Loud rather than debug: these keys never reach the graph, and the run
        # carries on as though the assistant had never set them.
        await logger.awarning(
            "Dropping context keys the graph does not declare",
            dropped_keys=dropped,
            declared_keys=sorted(properties),
        )
    return filtered_context


async def resolve_graph_context(graph: Any, context: dict[str, Any] | None) -> dict[str, Any]:
    """Trim a run's context to what the graph declares, for every streaming path.

    LangGraph builds the context object from the graph's own schema and raises a
    TypeError on a key it has never heard of, so an assistant carrying more than
    the graph declares has to be trimmed before the run starts. A graph that
    cannot describe its context — a JS graph, or one with no schema — takes the
    context as it stands.
    """
    if not context:
        return context or {}
    try:
        context_schema = graph.get_context_jsonschema()
    except Exception as exc:  # a graph that cannot describe itself still runs
        await logger.adebug(f"Failed to get context schema for filtering: {exc}", exc_info=exc)
        return context
    return await _filter_context_by_schema(context, context_schema)
