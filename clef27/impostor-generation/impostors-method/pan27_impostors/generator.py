"""The interface between the Impostors Method and an impostor generator.

Participants implement one class:

    from pan27_impostors import ImpostorGenerator

    class MyGenerator(ImpostorGenerator):
        def generate(self, text, n, text_id=None):
            return [...]  # n impostor documents for `text`

The Impostors Method calls ``fit`` once with all texts of the dataset and then the generator on the spot for
each text it needs impostors for. Each text gets impostors exactly once per run: a text that occurs in several
pairs is verified with the same impostors in all of them (and has one entry in impostors.jsonl).
"""
import importlib
import importlib.util
import inspect
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class ImpostorGenerationError(RuntimeError):
    """Raised when a generator cannot be loaded or returns invalid impostors. Generators may raise it too."""


class ImpostorGenerator(ABC):
    """Base class for impostor generators.

    Implement ``generate``; ``fit`` and ``describe`` are optional. A subclass without ``generate`` cannot be
    instantiated (``TypeError``). The Impostors Method calls the generator as ``generator(text, n, text_id)``,
    which runs ``generate`` and checks its output.

    :param seed: seed for ``self.rng``; use it for all randomness to keep runs reproducible.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.seconds: Dict[str, float] = {}  # generation time per text id, measured in __call__
        self.fit_seconds: Optional[float] = None  # time of fit, measured by the Impostors Method

    def fit(self, collection: Dict[str, str]) -> None:
        """Optional. Called once before generation with all texts of the dataset (id -> text).

        Override it if your generator uses in-domain material (e.g., selects impostors from the collection or
        builds an index). The default does nothing.
        """

    @abstractmethod
    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        """Required. Return exactly ``n`` impostor documents (strings) for ``text``.

        :param text: the text that needs impostors (and only this text: never look at the other text of a pair)
        :param n: number of impostors to return
        :param text_id: id of the text in the collection passed to ``fit``
        :raises ImpostorGenerationError: if no impostors can be generated for this text
        """

    def describe(self) -> Dict:
        """Optional. Metadata logged next to the impostors in impostors.jsonl (e.g., the model revision)."""
        return {}

    def __call__(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        """Run ``generate``, measure its time, and check that it returned a list of exactly ``n`` strings."""
        start = time.perf_counter()
        impostors = self.generate(text, n, text_id=text_id)
        self.seconds[text_id] = time.perf_counter() - start
        name = type(self).__name__
        if not isinstance(impostors, (list, tuple)) or not all(isinstance(i, str) for i in impostors):
            raise ImpostorGenerationError(f"{name}.generate must return a list of strings (text {text_id}).")
        if len(impostors) != n:
            raise ImpostorGenerationError(f"{name}.generate returned {len(impostors)} impostors instead of {n} (text {text_id}).")
        return list(impostors)


class PrecomputedImpostors(ImpostorGenerator):
    """Replays the impostors logged in a run's impostors.jsonl (organizers only).

    On TIRA, the participant's generator produces the impostors in the participant's container. The scores are
    then computed in a separate evaluator container without the participant's code or model: this class feeds the
    logged impostors into the official Impostors Method there, so that only the impostors influence the scores.
    """

    def __init__(self, impostors: Dict[str, List[str]]):
        super().__init__()
        self.impostors = impostors

    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        if text_id not in self.impostors:
            raise ImpostorGenerationError(f"No impostors logged for text {text_id}.")
        return self.impostors[text_id]


def load_generator(spec: str, **kwargs) -> ImpostorGenerator:
    """Instantiate a generator from ``path/to/file.py[:ClassName]`` or ``package.module[:ClassName]``.

    Without ``:ClassName``, the file or module must define exactly one ImpostorGenerator subclass. ``kwargs``
    are passed to the constructor. ``impostors-method run --generator ... --generator-args '{...}'`` calls this
    function, so you only need it to use a generator from Python::

        generator = load_generator("baseline-random-words/generator.py")
        generator = load_generator("baseline-koppel-winter/generator.py:InDomainImpostorGenerator", seed=1)
        impostors = generator("Some text ...", n=25)
    """
    target, _, class_name = spec.partition(":")
    if target.endswith(".py"):
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))  # allow imports of helper files next to the generator
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Cannot load module from {path}")
        module = sys.modules[path.stem] = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
               if issubclass(c, ImpostorGenerator) and c.__module__ == module.__name__]
    if class_name:
        classes = [c for c in classes if c.__name__ == class_name]
    if len(classes) != 1:
        raise ImpostorGenerationError(
            f"Expected one ImpostorGenerator subclass{' called ' + class_name if class_name else ''} in {target}, "
            f"found {[c.__name__ for c in classes]}.")
    return classes[0](**kwargs)
