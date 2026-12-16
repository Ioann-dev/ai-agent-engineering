"""Deeply immutable JSON-like containers for domain models.

Pydantic's ``frozen=True`` only protects field assignment. Nested ``dict`` and
``list`` values stay mutable, so a caller (or a tool) could change a message
after it was validated. These helpers copy on the way in and expose read-only
views: mappings become ``MappingProxyType``, sequences become tuples.
Serialization converts back to plain ``dict``/``list``.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import AfterValidator, PlainSerializer


def freeze(value: Any) -> Any:
    """Return a deep, read-only copy of JSON-like data."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(freeze(item) for item in value)
    return value


def thaw(value: Any) -> Any:
    """Return a deep, mutable (plain ``dict``/``list``) copy of frozen data."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [thaw(item) for item in value]
    return value


type FrozenJsonObject = Annotated[
    Mapping[str, Any], AfterValidator(freeze), PlainSerializer(thaw, return_type=Any)
]
type FrozenStrMap = Annotated[
    Mapping[str, str], AfterValidator(freeze), PlainSerializer(thaw, return_type=Any)
]
type FrozenAttributes = Annotated[
    Mapping[str, str | int | float | bool],
    AfterValidator(freeze),
    PlainSerializer(thaw, return_type=Any),
]
