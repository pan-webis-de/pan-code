"""Finds approaches, verification methods and metrics by name in all installed packages (Python entry points).

A package makes its approach available by naming it in its pyproject.toml::

    [project.entry-points."pan27_impostors.approaches"]
    MyLLMApproach = "my_llm_approach:MyLLMApproach"

After ``pip install``, ``impostor-cli run MyLLMApproach INPUT OUTPUT`` works. Any number of such packages can be
installed side by side, which is how the submissions are combined into one library.
"""
from importlib.metadata import EntryPoint, entry_points
from typing import Dict, List, Type

from pan27_impostors.generator import ImpostorGenerator, check_rules
from pan27_impostors.method import VerificationMethod
from pan27_impostors.metrics import Metric
from pan27_impostors.settings import APPROACH_PREFIX, from_environment


class RegistryError(LookupError):
    """A name is unknown, ambiguous, or does not refer to a suitable class."""


class Registry:
    """The classes that installed packages registered under one entry point group."""

    def __init__(self, group: str, base: Type):
        self.group, self.base = group, base

    def entries(self) -> Dict[str, List[EntryPoint]]:
        """Name -> entry points (more than one if several packages use the same name), without importing them."""
        found: Dict[str, List[EntryPoint]] = {}
        for entry in sorted(entry_points(group=self.group), key=lambda e: e.name):
            found.setdefault(entry.name, []).append(entry)
        return found

    def load(self, name: str) -> Type:
        """Import the class called ``name`` and check it."""
        entries = self.entries()
        if name not in entries:
            raise RegistryError(f"{name} is not installed (available: {', '.join(entries) or 'none'}). Install the "
                                f"package that provides it, e.g., pip install -e path/to/package.")
        if len(entries[name]) > 1:
            raise RegistryError(f"{name} is provided by several packages: "
                                f"{', '.join(sorted(e.dist.name for e in entries[name]))}. Rename or uninstall one.")
        cls = entries[name][0].load()
        if not isinstance(cls, type) or not issubclass(cls, self.base):
            raise RegistryError(f"{name} ({entries[name][0].value}) is not a subclass of {self.base.__name__}.")
        if cls.__name__ != name:
            raise RegistryError(f"{name} must be registered under its class name, {cls.__name__}.")
        if issubclass(cls, ImpostorGenerator):
            check_rules(cls)
        return cls


APPROACHES = Registry("pan27_impostors.approaches", ImpostorGenerator)
METHODS = Registry("pan27_impostors.methods", VerificationMethod)
METRICS = Registry("pan27_impostors.metrics", Metric)


def load_approach(name: str, **kwargs) -> ImpostorGenerator:
    """Instantiate an installed approach with the settings from the environment; ``kwargs`` take precedence."""
    cls = APPROACHES.load(name)
    return cls(**{**from_environment(cls, APPROACH_PREFIX), **kwargs})
