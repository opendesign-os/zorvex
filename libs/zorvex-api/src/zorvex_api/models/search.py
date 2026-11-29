"""What every search request shares: its page, its order and the fields it returns."""

from typing import Annotated

from pydantic import BaseModel, Field

from zorvex_api.models.enums import SortOrder

# The most results one search returns, as the Agent Server caps them; requests default to 10, as the SDK asks.
MAX_LIMIT = 1000
SearchLimit = Annotated[int, Field(ge=1, le=MAX_LIMIT, description="Maximum number of results.")]
SearchOffset = Annotated[int, Field(ge=0, description="Number of results to skip.")]


class SearchPage[Selected: str](BaseModel):
    """A page of search results, narrowed to the *Selected* fields; each search adds the ``sort_by`` it takes."""

    limit: SearchLimit = 10
    offset: SearchOffset = 0
    sort_order: SortOrder = Field(default="desc", description="Sort direction.")
    select: list[Selected] | None = Field(default=None, description="Fields to return; all fields when omitted.")
