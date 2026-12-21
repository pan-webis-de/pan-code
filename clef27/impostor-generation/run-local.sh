#!/usr/bin/env bash
# Runs the Impostors Method with an impostor generator and evaluates the result locally.
#
#   ./run-local.sh [GENERATOR] [DATASET_DIR] [OUTPUT_DIR]
#
# GENERATOR:   a directory containing generator.py, or path/to/file.py[:ClassName]
#              (default: baseline-random-words)
# DATASET_DIR: a directory containing pairs.jsonl and truth.jsonl, not the files themselves
#              (default: spot-check-dataset)
# OUTPUT_DIR:  results go to OUTPUT_DIR/run and OUTPUT_DIR/evaluation
#              (default: runs/<name of the generator's directory>)
# Paths are relative to your current directory; the defaults work from anywhere.
# Requires:    pip install -e impostors-method  (and the generator's dependencies)
#
# Examples (from clef27/impostor-generation):
#   ./run-local.sh                                  # random-words baseline on the spot-check dataset
#   ./run-local.sh baseline-llm-paraphrase          # -> runs/baseline-llm-paraphrase/{run,evaluation}
#   ./run-local.sh my-generator path/to/train runs/my-generator-train
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENERATOR="${1:-$HERE/baseline-random-words}"
DATASET="${2:-$HERE/spot-check-dataset}"
[ -d "$GENERATOR" ] && GENERATOR="$GENERATOR/generator.py"
NAME="$(basename "$(dirname "${GENERATOR%%:*}")")"
OUTPUT="${3:-$HERE/runs/$NAME}"

if ! command -v impostors-method >/dev/null; then
    echo "impostors-method not found, install it with: pip install -e $HERE/impostors-method" >&2
    exit 1
fi

echo "(1) Impostors Method with $GENERATOR"
impostors-method run --generator "$GENERATOR" --input "$DATASET/pairs.jsonl" \
    --output-directory "$OUTPUT/run" --jobs 0

echo -e "\n(2) Evaluation"
impostors-method evaluate --pairs "$DATASET/pairs.jsonl" --truth "$DATASET/truth.jsonl" --run "$OUTPUT/run" --group-by all \
    --output-directory "$OUTPUT/evaluation" --jobs 0

echo "Results: $OUTPUT/run/{predictions,impostors}.jsonl and $OUTPUT/evaluation/evaluation.json"
