"""Entity ids: UUIDs, as on the Agent Server, kept in their canonical form."""

from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, WithJsonSchema


def canonical(value: str) -> str:
    """*value* as its canonical UUID string, lowercase and hyphenated; anything else is no id."""
    try:
        return str(UUID(value))
    except ValueError:
        raise ValueError("must be a UUID") from None


# A thread, run, assistant, cron or checkpoint id, wherever a client gives one.
EntityId = Annotated[str, AfterValidator(canonical), WithJsonSchema({"type": "string", "format": "uuid"})]
