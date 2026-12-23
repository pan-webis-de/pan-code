"""Impostor Generation at PAN'27: base classes for approaches, the runner, and the evaluator.

Participants extend ``ImpostorGenerator`` (or ``CollectionImpostorGenerator``); everything else is fixed by the task.
"""
from pan27_impostors.evaluator import EvaluationData, Evaluator
from pan27_impostors.generation import generate_impostors
from pan27_impostors.generator import (
    CollectionImpostorGenerator, ImpostorGenerationError, ImpostorGenerator, RuleViolation, check_rules,
)
from pan27_impostors.method import ImpostorsMethod, Prediction, TextPair, VerificationMethod
from pan27_impostors.metrics import DecisionMetric, Metric, ScoreMetric
from pan27_impostors.registry import load_approach

__all__ = [
    "ImpostorGenerator", "CollectionImpostorGenerator", "ImpostorGenerationError", "RuleViolation", "check_rules",
    "generate_impostors", "load_approach",
    "Evaluator", "EvaluationData", "VerificationMethod", "ImpostorsMethod", "TextPair", "Prediction",
    "Metric", "ScoreMetric", "DecisionMetric",
]
__version__ = "0.4.0"
