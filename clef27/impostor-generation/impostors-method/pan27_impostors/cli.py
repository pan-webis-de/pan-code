"""Command line interface: ``impostors-method run | evaluate | tune-threshold``."""
import json
import logging
import time
from dataclasses import asdict, fields
from pathlib import Path

import click
import numpy as np

from pan27_impostors.generator import PrecomputedImpostors, load_generator
from pan27_impostors.io import (
    load_impostors, load_jsonl, load_pairs, load_truth, sha256, texts_from_pairs, write_jsonl, write_prototext,
)
from pan27_impostors.method import ImpostorsMethod, ImpostorsMethodConfig
from pan27_impostors.metrics import decision_measures, evaluate_predictions, impostor_statistics

_DEFAULTS = ImpostorsMethodConfig()


def config_options(func):
    """Expose every field of ImpostorsMethodConfig as a CLI option (the task fixes the defaults)."""
    for f in reversed(fields(ImpostorsMethodConfig)):
        default = getattr(_DEFAULTS, f.name)
        name = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            option = click.option(f"{name}/--no-{f.name.replace('_', '-')}", default=default, show_default=True)
        elif f.name == "disagreement":
            option = click.option(name, type=click.Choice(["unanswered", "different"]), default=default, show_default=True)
        else:
            option = click.option(name, type=type(default), default=default, show_default=True)
        func = option(func)
    return func


def _config(kwargs) -> ImpostorsMethodConfig:
    return ImpostorsMethodConfig(**{f.name: kwargs.pop(f.name) for f in fields(ImpostorsMethodConfig)})


@click.group()
@click.option("-v", "--verbose", is_flag=True)
def main(verbose):
    """Reference Impostors Method for the PAN'27 Impostor Generation task."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")


@main.command()
@click.option("--generator", "generator_spec", required=True,
              help="Your generator: path/to/file.py[:ClassName] or package.module[:ClassName].")
@click.option("--generator-args", default="{}", show_default=True,
              help="JSON object with keyword arguments for the generator's constructor.")
@click.option("--input", "input_path", type=Path, required=True, help="pairs.jsonl (or a directory containing it).")
@click.option("--output-directory", type=Path, required=True)
@click.option("--jobs", type=int, default=1, show_default=True,
              help="Processes for the scoring (0 = all cores); generation always runs in the main process.")
@config_options
def run(generator_spec, generator_args, input_path, output_directory, jobs, **kwargs):
    """Run the Impostors Method with your generator on all pairs.

    Writes predictions.jsonl, impostors.jsonl (every impostor your generator produced) and config.json.
    """
    config = _config(kwargs)
    args = json.loads(generator_args)
    generator = load_generator(generator_spec, **args)
    identity = {"generator": type(generator).__name__, "generator_args": args, "n": config.n_impostors}

    pairs = load_pairs(input_path)
    texts = texts_from_pairs(pairs)
    start = time.perf_counter()
    results, impostors = ImpostorsMethod(config).verify(pairs, texts, generator, jobs=jobs)
    total_seconds = round(time.perf_counter() - start, 3)  # fit + generation + verification

    metadata = generator.describe()
    write_jsonl([r.to_dict() for r in results], output_directory / "predictions.jsonl")
    write_jsonl(({"id": tid, "text_sha256": sha256(texts[tid]), **identity, "metadata": metadata,
                  "seconds": round(generator.seconds[tid], 3), "impostors": imps}
                 for tid, imps in impostors.items()), output_directory / "impostors.jsonl")
    with open(output_directory / "config.json", "w") as f:
        json.dump({"generator_spec": generator_spec, **identity, "metadata": metadata, "total_seconds": total_seconds,
                   "fit_seconds": generator.fit_seconds,
                   **asdict(config)}, f, indent=2)
    click.echo(f"Verified {len(results)} pairs; wrote predictions.jsonl and impostors.jsonl to {output_directory}")


@main.command()
@click.option("--truth", type=Path, required=True, help="truth.jsonl (or a directory containing it).")
@click.option("--run", "run_directory", type=Path, required=True,
              help="Output directory of 'run' (with impostors.jsonl and predictions.jsonl).")
@click.option("--output-directory", type=Path, help="Writes predictions.jsonl, evaluation.json and evaluation.prototext.")
@click.option("--jobs", type=int, default=1, show_default=True, help="Parallel processes (0 = all cores).")
@config_options
def evaluate(truth, run_directory, output_directory, jobs, **kwargs):
    """Evaluate a run: re-run the Impostors Method on the logged impostors and compute the measures.

    Re-running with the official settings makes the scores depend only on the impostors.
    """
    config = _config(kwargs)
    pairs = load_truth(truth)
    texts = texts_from_pairs(pairs)
    records = load_jsonl(Path(run_directory) / "impostors.jsonl")
    impostors = load_impostors(records)
    results, _ = ImpostorsMethod(config).verify(pairs, texts, PrecomputedImpostors(impostors), jobs=jobs, fit=False)
    predictions = [r.to_dict() for r in results]

    evaluation = evaluate_predictions(predictions, {p["id"]: bool(p["same"]) for p in pairs})
    evaluation.update(impostor_statistics(texts, impostors))
    seconds = [r["seconds"] for r in records if "seconds" in r]
    evaluation["mean_generation_seconds_per_text"] = sum(seconds) / len(seconds) if seconds else None
    # integrity checks: impostors belong to these texts, and the run's own predictions match the re-run
    evaluation["logged_text_hashes_consistent"] = all(
        sha256(texts[r["id"]]) == r.get("text_sha256", sha256(texts[r["id"]])) for r in records if r["id"] in texts)
    submitted = {p["id"]: p["score"] for p in load_jsonl(Path(run_directory) / "predictions.jsonl")}
    evaluation["run_predictions_consistent"] = all(abs(submitted.get(p["id"], -1) - p["score"]) < 1e-9 for p in predictions)

    click.echo(json.dumps(evaluation, indent=2))
    if output_directory:
        write_jsonl(predictions, output_directory / "predictions.jsonl")
        write_prototext(evaluation, output_directory / "evaluation.prototext")
        with open(output_directory / "evaluation.json", "w") as f:
            json.dump(evaluation, f, indent=2)


@main.command("tune-threshold")
@click.option("--truth", type=Path, required=True, help="truth.jsonl with 'same' labels.")
@click.option("--predictions", type=Path, required=True, help="predictions.jsonl of a run on the same pairs.")
@click.option("--objective", type=click.Choice(["accuracy", "f1", "c@1", "f05u"]), default="accuracy", show_default=True)
def tune_threshold(truth, predictions, objective):
    """Find the score threshold that maximizes OBJECTIVE on labelled pairs (e.g., the training data).

    The best threshold depends on the impostors, so tune it for the generator you use.
    """
    labels = {p["id"]: int(bool(p["same"])) for p in load_truth(truth)}
    preds = {p["id"]: p["score"] for p in load_jsonl(predictions, "predictions.jsonl")}
    ids = [i for i in labels if i in preds]
    y = [labels[i] for i in ids]
    scores = np.array([preds[i] for i in ids])
    candidates = np.unique(np.concatenate([[0.0], scores]))  # predict same author if score > threshold
    best = max(candidates, key=lambda t: decision_measures(y, (scores > t).astype(float))[objective])
    measures = decision_measures(y, (scores > best).astype(float))
    click.echo(json.dumps({"threshold": float(best), objective: measures[objective], "pairs": len(ids)}, indent=2))


if __name__ == "__main__":
    main()
