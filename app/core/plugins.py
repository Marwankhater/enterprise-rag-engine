"""Load a seam implementation from a dotted path in the environment.

A value is `package.module:factory`, where the factory takes the Settings object and returns an
object implementing the protocol. The object is checked against the protocol at startup, so a
mistake fails the first boot with the missing or unexpected attribute named, not the first request.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from app.core.config import Settings


class ComponentError(RuntimeError):
    """A seam named in the environment could not be loaded or does not implement its protocol."""


def import_factory(spec: str, *, variable: str) -> Callable[..., Any]:
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ComponentError(f"{variable} must look like 'package.module:factory', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ComponentError(f"{variable}: cannot import {module_name!r}: {exc}") from exc
    try:
        factory = getattr(module, attribute)
    except AttributeError as exc:
        raise ComponentError(f"{variable}: {module_name!r} has no attribute {attribute!r}") from exc
    if not callable(factory):
        raise ComponentError(f"{variable}: {spec!r} is not callable")
    return factory


def load_component[T](
    spec: str | None,
    protocol: type[T],
    settings: Settings,
    *,
    default: Callable[[Settings], T],
    variable: str,
) -> T:
    """Build the seam named by `spec`, or the built-in default when it is empty."""
    if not spec:
        return default(settings)
    factory = import_factory(spec, variable=variable)
    try:
        component = factory(settings)
    except TypeError as exc:
        raise ComponentError(f"{variable}: {spec!r} could not be built from Settings: {exc}") from exc
    if not isinstance(component, protocol):
        required = sorted(name for name in dir(protocol) if not name.startswith("_"))
        raise ComponentError(
            f"{variable}: {spec!r} does not implement {protocol.__name__}. The protocol requires: {', '.join(required)}"
        )
    return component
