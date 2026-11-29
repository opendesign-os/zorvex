"""The store as one user sees it: their own memory, the same through the API and in their runs.

The store keeps what agents remember about their users, so a user reads and
writes only their own namespaces: each is kept under ``("users", <identity>)``,
or, when it starts with a ``store.scopes`` prefix, under that prefix and the
user attributes it names (an ``org_id``, say), which users with the same values
share. Clients and graphs see namespaces without the scope; ``@auth.on.store``
handlers see them before it is added.
"""

from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from typing import cast
from urllib.parse import quote

import structlog
from fastapi import HTTPException
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

from zorvex_api.config import load_config
from zorvex_api.models import User

logger = structlog.get_logger(__name__)

_USERS = "users"


@cache
def _scopes() -> Mapping[str, list[str]]:
    """``store.scopes``: namespace prefix -> the user attributes scoping it. ``users`` stays per user."""
    scopes = dict(load_config().store.scopes)
    if scopes.pop(_USERS, None) is not None:
        logger.warning("store.scopes key %r is reserved and was ignored", _USERS)
    return scopes


def _label(value: str) -> str:
    """*value* as one namespace label: percent-encoded, periods included, as the store joins labels with them."""
    return quote(value, safe="").replace(".", "%2E")


def scope(namespace: Sequence[str], user: User) -> tuple[str, ...]:
    """The labels *user*'s *namespace* is kept under; 403 when the user lacks an attribute its scope needs."""
    scopes = _scopes()
    if namespace and (prefix := namespace[0]) in scopes:
        values: list[str] = []
        for attr in scopes[prefix]:
            value = getattr(user, attr, None)
            if value is None or value == "":
                raise HTTPException(403, f"User has no {attr!r} required for {prefix!r}-scoped store access")
            values.append(_label(str(value)))
        return (prefix, *values)
    return (_USERS, _label(user.identity))


class ScopedStore(BaseStore):
    """*store* as *user* sees it: each operation runs under the user's scope and answers without it."""

    def __init__(self, store: BaseStore, user: User) -> None:
        self.store = store
        self.user = user
        # BaseStore applies the TTL defaults before an operation reaches the store.
        self.supports_ttl = store.supports_ttl
        self.ttl_config = store.ttl_config

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        scoped = [self._scoped(op) for op in ops]
        results = self.store.batch([op for op, _ in scoped])
        return [_unscoped(op, result, head) for (op, head), result in zip(scoped, results, strict=True)]

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        scoped = [self._scoped(op) for op in ops]
        results = await self.store.abatch([op for op, _ in scoped])
        return [_unscoped(op, result, head) for (op, head), result in zip(scoped, results, strict=True)]

    def _scoped(self, op: Op) -> tuple[Op, tuple[str, ...]]:
        """*op* under the user's scope, and the scope's labels."""
        if isinstance(op, GetOp | PutOp):
            head = scope(op.namespace, self.user)
            return op._replace(namespace=(*head, *op.namespace)), head
        if isinstance(op, SearchOp):
            head = scope(op.namespace_prefix, self.user)
            return op._replace(namespace_prefix=(*head, *op.namespace_prefix)), head
        conditions = tuple(op.match_conditions or ())
        prefixes = [condition.path for condition in conditions if condition.match_type == "prefix"]
        head = scope(prefixes[0] if prefixes else (), self.user)
        scoped = tuple(
            condition._replace(path=(*head, *condition.path)) if condition.match_type == "prefix" else condition
            for condition in conditions
        )
        if not prefixes:
            scoped = (MatchCondition(match_type="prefix", path=head), *scoped)
        depth = None if op.max_depth is None else op.max_depth + len(head)
        return op._replace(match_conditions=scoped, max_depth=depth), head


def _unscoped(op: Op, result: Result, head: tuple[str, ...]) -> Result:
    """*op*'s *result* with the scope's labels taken off its namespaces."""
    if isinstance(op, ListNamespacesOp):
        return [namespace[len(head) :] for namespace in cast(list[tuple[str, ...]], result)]
    if isinstance(op, SearchOp):
        return [
            SearchItem(item.namespace[len(head) :], item.key, item.value, item.created_at, item.updated_at, item.score)
            for item in cast(list[SearchItem], result)
        ]
    if isinstance(result, Item):
        return Item(
            value=result.value,
            key=result.key,
            namespace=result.namespace[len(head) :],
            created_at=result.created_at,
            updated_at=result.updated_at,
        )
    return result
