"""Reference implementation of the Impostors Method for the PAN'27 Impostor Generation task.

The method is fixed for all participants; participants plug in their own ImpostorGenerator.
"""
from pan27_impostors.generator import ImpostorGenerationError, ImpostorGenerator, load_generator
from pan27_impostors.method import ImpostorsMethod, ImpostorsMethodConfig, PairResult
from pan27_impostors.metrics import evaluate_predictions

__all__ = [
    "ImpostorGenerator", "ImpostorGenerationError", "load_generator", "ImpostorsMethod", "ImpostorsMethodConfig", "PairResult",
    "evaluate_predictions",
]
__version__ = "0.2.0"
