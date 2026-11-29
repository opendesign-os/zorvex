"""Store endpoints for Agent Protocol.

Each operation authorizes with the value the SDK's ``Auth.types`` names for it
(``StorePut``, ``StoreGet``, ...). A handler scopes an operation by changing
``value["namespace"]`` in place, and the operation runs on what the handler
left; store items have no metadata, so a filter a handler returns has nothing
to narrow. Every operation then runs on the caller's own namespaces, those the
caller's runs see (core/store.py).
"""

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from langgraph.store.base import BaseStore, Item

from zorvex_api.core.auth import auth_dependency
from zorvex_api.core.authorization import Authorization, Authorize
from zorvex_api.core.database import db_manager
from zorvex_api.core.store import ScopedStore
from zorvex_api.models import (
    StoreDeleteRequest,
    StoreItem,
    StoreListNamespacesRequest,
    StoreListNamespacesResponse,
    StorePutRequest,
    StoreSearchRequest,
    StoreSearchResponse,
)
from zorvex_api.models.errors import BAD_REQUEST
from zorvex_api.models.store import StoreSearchItem

router = APIRouter(tags=["Store"], dependencies=auth_dependency)


@router.put("/store/items", status_code=204)
async def put_store_item(
    request: StorePutRequest,
    authorize: Authorization = Authorize("store", "put"),
) -> Response:
    """Create or update an item in the store.

    If an item with the same namespace and key already exists, its value is
    overwritten. Values must be JSON objects (dictionaries).
    """
    value: dict[str, Any] = {
        "namespace": tuple(request.namespace),
        "key": request.key,
        "value": request.value,
        "index": request.index,
    }
    await authorize(value)
    await _store(authorize).aput(
        tuple(value["namespace"]),
        value["key"],
        value["value"],
        index=value["index"],
        **({} if request.ttl is None else {"ttl": request.ttl}),
    )
    return Response(status_code=204)


@router.get("/store/items", response_model=StoreItem | None, responses={**BAD_REQUEST})
async def get_store_item(
    key: str | None = Query(None, description="Key of the item to retrieve."),
    namespace: str = Query("", description="Namespace path, its labels joined with dots."),
    refresh_ttl: bool | None = Query(None, description="Refresh the item's TTL on read."),
    authorize: Authorization = Authorize("store", "get"),
) -> StoreItem | None:
    """Get an item from the store by key.

    Answers null when no item exists at the namespace and key, as the Agent
    Server does, and 400 without a key.
    """
    if not key:
        raise HTTPException(400, "Key is required")
    value: dict[str, Any] = {"namespace": tuple(label for label in namespace.split(".") if label), "key": key}
    await authorize(value)
    item = await _store(authorize).aget(
        tuple(value["namespace"]),
        value["key"],
        **({} if refresh_ttl is None else {"refresh_ttl": refresh_ttl}),
    )
    return None if item is None else StoreItem(**_item_fields(item))


@router.delete("/store/items", status_code=204)
async def delete_store_item(
    request: StoreDeleteRequest,
    authorize: Authorization = Authorize("store", "delete"),
) -> Response:
    """Delete an item from the store."""
    value: dict[str, Any] = {"namespace": tuple(request.namespace), "key": request.key}
    await authorize(value)
    await _store(authorize).adelete(tuple(value["namespace"]), value["key"])
    return Response(status_code=204)


@router.post("/store/items/search", response_model=StoreSearchResponse)
async def search_store_items(
    request: StoreSearchRequest,
    authorize: Authorization = Authorize("store", "search"),
) -> StoreSearchResponse:
    """Search items in the store.

    Filter items by namespace prefix, key-value metadata filters, or semantic
    query. Results are paginated via `limit` and `offset`. An empty prefix
    searches the caller's own namespaces; a `store.scopes` prefix, that scope.
    """
    value: dict[str, Any] = {
        "namespace": tuple(request.namespace_prefix or ()),
        "filter": request.filter,
        "limit": request.limit,
        "offset": request.offset,
        "query": request.query,
    }
    await authorize(value)
    items = await _store(authorize).asearch(
        tuple(value["namespace"]),
        query=value["query"],
        filter=value["filter"],
        limit=value["limit"],
        offset=value["offset"],
        **({} if request.refresh_ttl is None else {"refresh_ttl": request.refresh_ttl}),
    )
    return StoreSearchResponse(items=[StoreSearchItem(**_item_fields(item), score=item.score) for item in items])


@router.post("/store/namespaces", response_model=StoreListNamespacesResponse)
async def list_namespaces(
    request: StoreListNamespacesRequest,
    authorize: Authorization = Authorize("store", "list_namespaces"),
) -> StoreListNamespacesResponse:
    """List namespaces in the store.

    Returns the namespace paths that contain items. Filter by prefix, suffix,
    or maximum depth. Without a prefix, the caller's own namespaces; with a
    `store.scopes` prefix, that scope's.
    """
    value: dict[str, Any] = {
        "namespace": tuple(request.prefix) if request.prefix else None,
        "suffix": tuple(request.suffix) if request.suffix else None,
        "max_depth": request.max_depth,
        "limit": request.limit,
        "offset": request.offset,
    }
    await authorize(value)
    namespaces = await _store(authorize).alist_namespaces(
        prefix=tuple(value["namespace"]) if value["namespace"] else None,
        suffix=tuple(value["suffix"]) if value["suffix"] else None,
        max_depth=value["max_depth"],
        limit=value["limit"],
        offset=value["offset"],
    )
    return StoreListNamespacesResponse(namespaces=[list(namespace) for namespace in namespaces])


def _store(authorize: Authorization) -> BaseStore:
    """The store as the caller sees it."""
    return ScopedStore(db_manager.get_store(), authorize.user)


def _item_fields(item: Item) -> dict[str, Any]:
    """The API fields of a stored item."""
    return {
        "namespace": list(item.namespace),
        "key": item.key,
        "value": item.value,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }
