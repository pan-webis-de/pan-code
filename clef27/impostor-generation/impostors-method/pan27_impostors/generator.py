"""Base classes for impostor generators, and the rules they enforce.

Every impostor generation approach extends one of two classes:

===============================  ==========================================================================
Base class                       The approach sees
===============================  ==========================================================================
``ImpostorGenerator``            one text at a time. Never the other text of the pair, never an id or label.
``CollectionImpostorGenerator``  the same, plus a collection of in-domain texts (``fit``), without any pairing.
                                 The path to the collection is set with ``IMPOSTOR_COLLECTION``.
===============================  ==========================================================================

Example::

    from pan27_impostors import ImpostorGenerator

    class MyLLMApproach(ImpostorGenerator):
        def generate(self, text, n):
            return [...]  # n impostor documents for `text`

The rules are checked when the class is defined and again when it is loaded (:func:`check_rules`), so a class that
breaks them cannot be run. 
"""
import inspect
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Type, final

import numpy as np


class ImpostorGenerationError(RuntimeError):
    """Raised when a generator returns invalid impostors. Generators may raise it if they cannot serve a text."""


class RuleViolation(TypeError):
    """Raised when an approach's class breaks the rules of the task (e.g., asks for more than one text)."""


class ImpostorGenerator(ABC):
    """An approach that sees one text at a time, and nothing else.

    Implement ``generate``. Optional: ``__init__`` (load models; every parameter can be set with an
    environment variable, e.g., ``temperature`` with ``IMPOSTOR_TEMPERATURE``, see settings.py) and ``describe``. Everything marked ``@final`` belongs to the task and cannot be overridden.

    :param seed: seed for ``self.rng``; use it for all randomness to keep runs reproducible.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def generate(self, text: str, n: int) -> List[str]:
        """Required. Return exactly ``n`` impostor documents for ``text``.

        The signature is fixed: there is no parameter for the other text of the pair, a pair id or a text id.

        :param text: the one text that needs impostors
        :param n: number of impostors to return
        :raises ImpostorGenerationError: if no impostors can be generated for this text
        """

    def describe(self) -> Dict:
        """Optional. JSON-serializable metadata logged with the impostors (e.g., the model and its revision)."""
        return {}

    # ------------------------------------------------------------------ fixed by the task
    @final
    @classmethod
    def sees(cls) -> str:
        """What this approach gets to see; follows from the base class and cannot be overridden."""
        return "one text + collection" if issubclass(cls, CollectionImpostorGenerator) else "one text"

    @final
    def __call__(self, text: str, n: int) -> List[str]:
        """Run ``generate`` on one text and check that it returned exactly ``n`` strings."""
        impostors = self.generate(text, n)
        name = type(self).__name__
        if not isinstance(impostors, (list, tuple)) or not all(isinstance(i, str) for i in impostors):
            raise ImpostorGenerationError(f"{name}.generate must return a list of strings.")
        if len(impostors) != n:
            raise ImpostorGenerationError(f"{name}.generate returned {len(impostors)} impostors instead of {n}.")
        return list(impostors)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "CollectionImpostorGenerator" in globals():  # not yet while this module defines that class itself
            check_rules(cls)


class CollectionImpostorGenerator(ImpostorGenerator):
    """An approach that additionally sees a collection of in-domain texts, but nothing about pairs.

    Extend this class only if you need in-domain material, e.g., to select impostors from it. The framework reads the
    collection from the path in the environment variable ``IMPOSTOR_COLLECTION`` and passes it to ``fit``.
    """

    @abstractmethod
    def fit(self, collection: Tuple[str, ...]) -> None:
        """Required. Called once, before ``generate``.

        :param collection: distinct in-domain texts, without ids and in an order that is unrelated to any pairs. It
            may contain the texts later passed to ``generate`` (if ``IMPOSTOR_COLLECTION`` is the dataset itself), and
            then also their unknown partners.
        """


_FINAL = ("__call__", "sees")


def check_rules(cls: Type[ImpostorGenerator]) -> None:
    """Raise :class:`RuleViolation` if ``cls`` breaks a rule that the base classes state."""
    name = cls.__name__
    for method in _FINAL:
        if inspect.getattr_static(cls, method) is not inspect.getattr_static(ImpostorGenerator, method):
            raise RuleViolation(f"{name} overrides {method}, which is fixed by the task.")

    parameters = list(inspect.signature(cls.generate).parameters.values())[1:]  # without self
    if [p.name for p in parameters] != ["text", "n"] or any(p.kind is not p.POSITIONAL_OR_KEYWORD for p in parameters):
        raise RuleViolation(f"{name}.generate must have the signature generate(self, text, n): an approach sees only "
                            f"one text. Found generate{inspect.signature(cls.generate)}.")

    if hasattr(cls, "fit") and not issubclass(cls, CollectionImpostorGenerator):
        raise RuleViolation(f"{name} defines fit but extends ImpostorGenerator, which sees only one text. Extend "
                            f"CollectionImpostorGenerator to declare that your approach uses a collection of texts.")

    if "collection" in inspect.signature(cls).parameters:
        raise RuleViolation(f"{name}: a constructor parameter 'collection' is reserved. Extend CollectionImpostorGenerator; "
                            f"the framework reads the collection and passes it to fit.")
