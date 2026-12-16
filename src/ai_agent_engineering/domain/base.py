"""Base class for domain models."""

from pydantic import BaseModel, ConfigDict


class DomainModel(BaseModel):
    """Immutable, strict-by-default base for all domain models.

    Instances are frozen and reject unknown fields. Container fields use tuples
    where possible; ``dict`` fields are copied on validation but remain
    shallowly mutable, so treat them as read-only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
