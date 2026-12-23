"""Command line interface: ``impostor-cli run | evaluate | list | compare | tune-threshold``."""
import json
import os
from pathlib import Path
from typing import Dict, List, Type

import click
import numpy as np

from pan27_impostors import __version__
from pan27_impostors.evaluator import EvaluationData, Evaluator
from pan27_impostors.generation import N_IMPOSTORS, generate_impostors, load_collection
from pan27_impostors.generator import ImpostorGenerationError, CollectionImpostorGenerator, RuleViolation
from pan27_impostors.io import (
    IMPOSTORS_FILE, impostor_id, load_jsonl, load_pairs, load_truth, write_jsonl, write_prototext,
)
from pan27_impostors.metrics import Accuracy, CAt1, F1, F05u
from pan27_impostors.registry import APPROACHES, METHODS, METRICS, Registry, RegistryError
from pan27_impostors.settings import (
    APPROACH_PREFIX, COLLECTION_VARIABLE, METHOD_PREFIX, SettingsError, from_environment, loggable, parameters,
    unused_variables,
)


def _load(registry: Registry, name: str) -> Type:
    try:
        return registry.load(name)
    except (RegistryError, RuleViolation) as e:
        raise click.UsageError(str(e))


def _settings(cls: Type, prefix: str) -> Dict:
    """The constructor arguments of ``cls`` from the environment, reported on stderr."""
    try:
        arguments = from_environment(cls, prefix)
    except SettingsError as e:
        raise click.UsageError(str(e))
    for name, value in loggable(arguments).items():
        click.echo(f"{prefix}{name.upper()}={value}", err=True)
    unused = unused_variables(cls, prefix)
    if unused:
        click.echo(f"Warning: {cls.__name__} does not use {', '.join(unused)}.", err=True)
    return arguments


@click.group()
@click.version_option(__version__)
def main():
    """Impostor Generation at PAN'27: generate impostors with any installed approach and evaluate them."""


@main.command()
@click.argument("approach")
@click.argument("input_path", metavar="INPUT", type=click.Path(exists=True, path_type=Path))
@click.argument("output", metavar="OUTPUT", type=click.Path(file_okay=False, path_type=Path))
@click.option("--n-impostors", type=click.IntRange(min=1), default=N_IMPOSTORS, show_default=True,
              help="Impostors per text (the task fixes the default).")
def run(approach, input_path, output, n_impostors):
    """Generate impostors with APPROACH for all texts in INPUT and save them in OUTPUT.

    APPROACH is the class name of an installed approach (see 'impostor-cli list'), INPUT is pairs.jsonl or a directory
    containing it. Writes impostors.jsonl.gz (one line per text) and config.json to the directory OUTPUT.

    Everything specific to the approach is set with environment variables (see 'impostor-cli list'), e.g.,
    IMPOSTOR_SEED=1. Approaches that use a collection of texts read it from the path in IMPOSTOR_COLLECTION.
    """
    cls = _load(APPROACHES, approach)
    args = _settings(cls, APPROACH_PREFIX)
    try:
        pairs = load_pairs(input_path)
        collection, collection_info = None, None
        if issubclass(cls, CollectionImpostorGenerator):
            path = os.environ.get(COLLECTION_VARIABLE)
            if not path:
                raise click.UsageError(f"{approach} uses a collection of texts: set {COLLECTION_VARIABLE} to its "
                                       f"path, e.g., {COLLECTION_VARIABLE}={input_path} to use the dataset itself.")
            collection = load_collection(path)
            dataset = {text for p in pairs for text in p["pair"]}
            collection_info = {"path": path, "texts": len(set(collection)),
                               "texts_also_in_input": len(dataset & set(collection))}
        generator = cls(**args)
        records, timing = generate_impostors(generator, pairs, n_impostors, collection)
    except (ImpostorGenerationError, FileNotFoundError) as e:
        raise click.ClickException(str(e))

    identity = {"generator": approach, "generator_args": loggable(args), "n": n_impostors, "metadata": generator.describe()}
    write_jsonl(({"id": r["id"], "text_sha256": r["text_sha256"], **identity, "seconds": r["seconds"],
                  "impostors": r["impostors"],
                  "impostor_ids": [impostor_id(approach, identity["generator_args"], r["id"], i, impostor)
                                   for i, impostor in enumerate(r["impostors"])]} for r in records),
                output / IMPOSTORS_FILE)
    _write_json({**identity, "sees": generator.sees(), "collection": collection_info, **timing, "version": __version__}, output / "config.json")
    click.echo(f"{approach} generated {n_impostors} impostors for each of {len(records)} texts: {output / IMPOSTORS_FILE}")


@main.command()
@click.argument("input_path", metavar="INPUT", type=click.Path(exists=True, path_type=Path))
@click.argument("output", metavar="OUTPUT", type=click.Path(file_okay=False, path_type=Path))
@click.option("--pairs", type=click.Path(exists=True, path_type=Path), help="Pairs, if not in INPUT.")
@click.option("--truth", type=click.Path(exists=True, path_type=Path), help="Truth, if not in INPUT.")
@click.option("--impostors", type=click.Path(exists=True, path_type=Path),
              help="Impostors (OUTPUT of 'run'), if not in INPUT.")
@click.option("--method", default="ImpostorsMethod", show_default=True,
              help="Step 1: verification method; its hyperparameters are set with IMPOSTOR_METHOD_<NAME>.")
@click.option("--metric", "metric_names", multiple=True,
              help="Step 2: metric to compute (repeatable) [default: all measures of the task].")
@click.option("--group-by", multiple=True,
              help="Also report the measures per value of this field of 'groups' in truth.jsonl (repeatable; 'all': "
                   "every field that occurs). Pairs without the field are reported as 'no entry'.")
@click.option("--n-impostors", type=click.IntRange(min=1), default=N_IMPOSTORS, show_default=True,
              help="Required number of impostors per text.")
@click.option("--jobs", type=click.IntRange(min=0), default=1, show_default=True,
              help="Parallel processes (0 = all cores).")
def evaluate(input_path, output, pairs, truth, impostors, method, metric_names, group_by, n_impostors, jobs):
    """Evaluate the impostors in INPUT and save the results in OUTPUT.

    INPUT is a directory with pairs.jsonl, truth.jsonl and impostors.jsonl.gz, or a .json file with their paths:
    {"pairs": "...", "truth": "...", "impostors": "..."}.

    \b
    Step 1: pairs + impostors -> predictions  (--method, IMPOSTOR_METHOD_*)
    Step 2: predictions + truth -> measures   (--metric, --group-by)

    Writes predictions.jsonl, evaluation.json, evaluation.prototext and config.json to the directory OUTPUT.
    """
    cls = _load(METHODS, method)
    args = _settings(cls, METHOD_PREFIX)
    verification_method = cls(**args)
    metrics = [_load(METRICS, name)() for name in metric_names] or None
    evaluator = Evaluator(verification_method, metrics)
    try:
        data = EvaluationData.load(input_path, pairs, truth, impostors, n_impostors)
    except (ValueError, FileNotFoundError) as e:
        raise click.ClickException(str(e))

    predictions = evaluator.predict(data.pairs, data.impostors, jobs=jobs)  # step 1
    impostor_ids = data.impostor_ids
    write_jsonl([p.to_dict(impostor_ids) for p in predictions], output / "predictions.jsonl")

    evaluation = {**evaluator.score(predictions, data.truth), **data.statistics()}  # step 2
    write_prototext(evaluation, output / "evaluation.prototext")  # the TIRA leaderboard: overall measures only
    fields = data.group_fields if "all" in group_by else list(dict.fromkeys(group_by))
    if fields:
        evaluation["groups"] = evaluator.score_by_group(predictions, data.truth, fields)
    _write_json(evaluation, output / "evaluation.json")
    _write_json({"method": method, "method_args": verification_method.config(), "n": n_impostors,
                 "metrics": [type(m).__name__ for m in evaluator.metrics], "version": __version__},
                output / "config.json")
    click.echo(json.dumps(evaluation, indent=2))


@main.command("list")
def list_installed():
    """List the installed approaches, methods and metrics.

    Shows what each approach gets to see and the environment variables that set its parameters.

    Exits with status 1 if an installed approach cannot be loaded or breaks the rules.
    """
    failed = False
    click.echo("Approaches (impostor-cli run APPROACH INPUT OUTPUT):")
    for name, entries in APPROACHES.entries().items():
        package = ", ".join(e.dist.name for e in entries)
        try:
            cls = APPROACHES.load(name)
            variables = _describe_variables(cls, APPROACH_PREFIX)
            if issubclass(cls, CollectionImpostorGenerator):
                variables.insert(0, f"{COLLECTION_VARIABLE} (required)")
            status = f"sees: {cls.sees()}" + "".join(f"\n      {v}" for v in variables)
        except Exception as e:  # an approach that cannot be imported must not hide the others
            failed, status = True, f"ERROR: {type(e).__name__}: {e}"
        click.echo(f"  {name}  [{package}]  {status}")
    click.echo("Methods (impostor-cli evaluate --method METHOD):")
    for name in METHODS.entries():
        click.echo(f"  {name}" + "".join(f"\n      {v}" for v in _describe_variables(METHODS.load(name), METHOD_PREFIX)))
    click.echo(f"Metrics (evaluate --metric): {', '.join(METRICS.entries())}")
    if failed:
        raise SystemExit(1)


def _describe_variables(cls: Type, prefix: str) -> List[str]:
    return [f"{variable} " + ("(required)" if p.default is p.empty else f"[default: {p.default}]")
            for variable, p in parameters(cls, prefix).items()]


def _write_json(content, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


OBJECTIVES = {m.key: m() for m in (Accuracy, F1, CAt1, F05u)}


@main.command("tune-threshold")
@click.option("--truth", type=Path, required=True, help="truth.jsonl with 'same' labels.")
@click.option("--predictions", type=Path, required=True, help="predictions.jsonl written by 'evaluate' for the same pairs.")
@click.option("--objective", type=click.Choice(list(OBJECTIVES)), default="accuracy", show_default=True)
def tune_threshold(truth, predictions, objective):
    """Find the score threshold that maximizes OBJECTIVE on labelled pairs (e.g., the training data).

    The best threshold depends on the impostors, so tune it for the generator you use.
    """
    labels = {p["id"]: int(bool(p["same"])) for p in load_truth(truth)}
    preds = {p["id"]: p["score"] for p in load_jsonl(predictions, "predictions.jsonl")}
    ids = [i for i in labels if i in preds]
    y = np.array([labels[i] for i in ids], float)
    scores = np.array([preds[i] for i in ids])
    candidates = np.unique(np.concatenate([[0.0], scores]))  # predict same author if score > threshold

    def value(threshold: float) -> float:
        return OBJECTIVES[objective].measure(y, (scores > threshold).astype(float))

    best = max(candidates, key=value)
    click.echo(json.dumps({"threshold": float(best), objective: value(best), "pairs": len(ids)}, indent=2))


COMPARE_MEASURES = ("test_overall", "threshold_overall", "auc", "brier", "test_c@1", "test_f05u", "test_f1",
                    "test_coverage", "share_impostors_dropped", "mean_generation_seconds_per_text")


def _run_name(path: Path) -> str:
    """runs/<name>/evaluation[/evaluation.json] -> <name>; otherwise the directory's name."""
    directory = path.parent if path.is_file() else path
    return directory.parent.name if directory.name == "evaluation" else directory.name


def _format_value(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


@main.command()
@click.argument("evaluations", nargs=-1, required=True, type=Path)
@click.option("--measure", "measures", multiple=True,
              help=f"Measure to show (repeatable) [default: {', '.join(COMPARE_MEASURES)}].")
@click.option("--sort-by", default="test_overall", show_default=True,
              help="Measure to sort by, best first ('brier' is 1 − Brier score, so higher is better for all "
                   "measures except mean_generation_seconds_per_text and share_impostors_dropped).")
@click.option("--format", "output_format", type=click.Choice(["text", "markdown", "csv"]), default="text",
              show_default=True)
def compare(evaluations, measures, sort_by, output_format):
    """Compare the results of several evaluated runs in one table.

    EVALUATIONS are output directories of 'evaluate' (or the evaluation.json files in them), e.g.,
    runs/*/evaluation. Only compare runs that were evaluated on the same dataset.
    """
    rows = []
    for path in evaluations:
        file = path / "evaluation.json" if path.is_dir() else path
        if not file.is_file():
            raise click.UsageError(f"No evaluation.json in {path}; run 'impostor-cli evaluate' first.")
        with open(file) as f:
            rows.append((_run_name(path), json.load(f)))
    measures = list(measures) or list(COMPARE_MEASURES)

    lower_is_better = {"mean_generation_seconds_per_text", "share_impostors_dropped", "pairs_without_valid_impostors"}
    sign = 1 if sort_by in lower_is_better else -1
    rows.sort(key=lambda row: (row[1].get(sort_by) is None, sign * (row[1].get(sort_by) or 0)))

    pairs = {row[1].get("pairs") for row in rows}
    if len(pairs) > 1:
        click.echo(f"Warning: the runs were evaluated on different numbers of pairs ({sorted(pairs, key=str)}).",
                   err=True)

    header = ["run", *measures]
    table = [[name, *(_format_value(evaluation.get(m)) for m in measures)] for name, evaluation in rows]
    if output_format == "csv":
        import csv
        import sys
        writer = csv.writer(sys.stdout)
        writer.writerow(header)
        writer.writerows([[name, *(evaluation.get(m) for m in measures)] for name, evaluation in rows])
    elif output_format == "markdown":
        click.echo("| " + " | ".join(header) + " |")
        click.echo("|" + "|".join(["---"] + ["---:"] * len(measures)) + "|")
        for line in table:
            click.echo("| " + " | ".join(line) + " |")
    else:
        widths = [max(len(str(line[i])) for line in [header, *table]) for i in range(len(header))]
        for line in [header, *table]:
            click.echo("  ".join([line[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(line[1:], widths[1:])]))


if __name__ == "__main__":
    main()
