"""Everything specific to an approach or a verification method is set with environment variables.

Each parameter of a constructor is one variable, named after it::

    class MyLLMApproach(ImpostorGenerator):
        def __init__(self, temperature: float = 1.0, seed: int = 42): ...   # IMPOSTOR_TEMPERATURE, IMPOSTOR_SEED

    IMPOSTOR_TEMPERATURE=0.7 impostor-cli run MyLLMApproach INPUT OUTPUT

The value is converted to the parameter's type (its annotation); a variable that is not set (or empty) leaves the
parameter's default. The hyperparameters of verification methods have the prefix ``IMPOSTOR_METHOD_`` instead, so that
the settings of an approach never change the evaluation (e.g., both have a ``seed``).

``IMPOSTOR_COLLECTION`` is the path to the in-domain texts for every ``CollectionImpostorGenerator``. The framework reads
them (see generation.py), not the approach.
"""
import inspect
import json
import os
import re
from typing import Any, Dict, Literal, Type, Union, get_args, get_origin, get_type_hints

APPROACH_PREFIX = "IMPOSTOR_"
METHOD_PREFIX = "IMPOSTOR_METHOD_"
COLLECTION_VARIABLE = "IMPOSTOR_COLLECTION"

_TRUE, _FALSE = ("1", "true", "yes", "on"), ("0", "false", "no", "off")
_SECRET_RE = re.compile(r"key|token|secret|password", re.IGNORECASE)


class SettingsError(ValueError):
    """An environment variable is missing or has an unsuitable value."""


def _convert(value: str, kind: Any) -> Any:
    if get_origin(kind) is Union:  # Optional[X]
        kind = next(k for k in get_args(kind) if k is not type(None))
    if get_origin(kind) is Literal:
        if value not in get_args(kind):
            raise ValueError(f"must be one of {', '.join(map(str, get_args(kind)))}")
        return value
    if kind is bool:
        if value.lower() not in _TRUE + _FALSE:
            raise ValueError("must be true or false")
        return value.lower() in _TRUE
    if kind in (int, float, str):
        return kind(value)
    return json.loads(value)  # lists, dicts, ...


def parameters(cls: Type, prefix: str) -> Dict[str, inspect.Parameter]:
    """Environment variable -> parameter of the constructor of ``cls``."""
    return {prefix + name.upper(): p for name, p in inspect.signature(cls).parameters.items()
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}


def from_environment(cls: Type, prefix: str) -> Dict[str, Any]:
    """The constructor arguments of ``cls`` that are set in the environment."""
    hints = get_type_hints(cls.__init__)
    arguments = {}
    for variable, parameter in parameters(cls, prefix).items():
        value = os.environ.get(variable, "")
        if value == "":
            if parameter.default is parameter.empty:
                raise SettingsError(f"{cls.__name__} requires the environment variable {variable}.")
            continue
        fallback = str if parameter.default in (None, parameter.empty) else type(parameter.default)
        try:
            arguments[parameter.name] = _convert(value, hints.get(parameter.name, fallback))
        except ValueError as e:
            raise SettingsError(f"{variable}={value!r} is not valid for {cls.__name__}: {e}") from e
    return arguments


def unused_variables(cls: Type, prefix: str) -> list:
    """Variables with the prefix that ``cls`` does not know, e.g., because of a typo."""
    known = {*parameters(cls, prefix), COLLECTION_VARIABLE}
    return sorted(v for v in os.environ if v.startswith(prefix) and v not in known
                  and (prefix == METHOD_PREFIX or not v.startswith(METHOD_PREFIX)))


def loggable(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """The arguments as they are logged: values that look like credentials by their name are hidden."""
    return {k: "***" if _SECRET_RE.search(k) else v for k, v in arguments.items()}
