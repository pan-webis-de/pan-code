#!/usr/bin/env bash
# Generates impostors with an installed approach and evaluates them (both steps that TIRA runs).
#
#   ./run-local.sh [APPROACH] [DATASET_DIR] [OUTPUT_DIR]
#
# APPROACH:    name of an installed approach, see `impostor-cli list` (default: RandomWordsImpostorGenerator)
# DATASET_DIR: a directory containing pairs.jsonl and truth.jsonl (default: spot-check-dataset)
# OUTPUT_DIR:  results go to OUTPUT_DIR/run and OUTPUT_DIR/evaluation (default: runs/<APPROACH>)
# Settings of the approach are environment variables, see `impostor-cli list`.
# Requires:    pip install -e impostors-method -e <directory of the approach>
#
# Examples (from clef27/impostor-generation):
#   ./run-local.sh                                  # random-words baseline on the spot-check dataset
#   ./run-local.sh LLMApiImpostorGenerator          # needs OPENAI_API_KEY -> runs/LLMApiImpostorGenerator/{run,evaluation}
#   IMPOSTOR_COLLECTION=spot-check-dataset ./run-local.sh InDomainImpostorGenerator
#   ./run-local.sh MyLLMApproach path/to/train runs/my-llm-approach-train
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPROACH="${1:-RandomWordsImpostorGenerator}"
DATASET="${2:-$HERE/spot-check-dataset}"
OUTPUT="${3:-$HERE/runs/$APPROACH}"

if ! command -v impostor-cli >/dev/null; then
    echo "impostor-cli not found, install it with: pip install -e $HERE/impostors-method" >&2
    exit 1
fi

impostor-cli run "$APPROACH" "$DATASET" "$OUTPUT/run"
impostor-cli evaluate "$DATASET" "$OUTPUT/evaluation" --impostors "$OUTPUT/run" --group-by all --jobs 0
echo "Results: $OUTPUT/run/impostors.jsonl.gz and $OUTPUT/evaluation/evaluation.json"
