#!/usr/bin/env bash
# Serves IMPOSTOR_MODEL with `transformers serve` in this container and runs HuggingFaceEndpointImpostorGenerator on it.
#
#   serve-and-run.sh INPUT OUTPUT
set -euo pipefail

export IMPOSTOR_MODEL="${IMPOSTOR_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
PORT="${PORT:-8000}"
export IMPOSTOR_BASE_URL="http://localhost:$PORT/v1"

# without do_sample, transformers serve ignores the temperature for models whose generation_config.json does not sample
if [ -z "${IMPOSTOR_EXTRA_BODY:-}" ]; then
    export IMPOSTOR_EXTRA_BODY='{"generation_config": "{\"do_sample\": true}"}'
fi

transformers serve "$IMPOSTOR_MODEL" --port "$PORT" ${SERVE_ARGS:-} &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

until python3 -c "import urllib.request as r; r.urlopen('http://localhost:$PORT/health', timeout=5)" 2>/dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "transformers serve stopped before it was ready" >&2; exit 1; }
    sleep 2
done
impostor-cli run HuggingFaceEndpointImpostorGenerator "$1" "$2"
