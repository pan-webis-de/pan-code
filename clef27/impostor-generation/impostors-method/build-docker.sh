#!/usr/bin/env bash
# Builds the base/evaluator image ghcr.io/pan-webis-de/pan27-impostors-method, tagged with the version from
# pyproject.toml and as latest.
#
#   ./build-docker.sh                  # local build for this machine's architecture (for testing, no push)
#   ./build-docker.sh --push           # organizers: build for linux/amd64 (TIRA) + linux/arm64 (Apple Silicon) and push
#   ./build-docker.sh --push --force   # overwrite a version that is already on ghcr.io (avoid once participants use it)
#
# Pushing requires `docker login ghcr.io` with a GitHub token that has write:packages for pan-webis-de.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=ghcr.io/pan-webis-de/pan27-impostors-method
PLATFORMS=linux/amd64,linux/arm64
BUILDER=pan27-multiarch

VERSION=$(sed -n 's/^version *= *"\(.*\)"/\1/p' impostors-method/pyproject.toml)
PKG_VERSION=$(sed -n 's/^__version__ *= *"\(.*\)"/\1/p' impostors-method/pan27_impostors/__init__.py)
if [ -z "$VERSION" ] || [ "$VERSION" != "$PKG_VERSION" ]; then
    echo "Version mismatch: pyproject.toml has '$VERSION', pan27_impostors/__init__.py has '$PKG_VERSION'" >&2
    exit 1
fi

PUSH=false FORCE=false
for arg in "$@"; do
    case "$arg" in
        --push) PUSH=true ;;
        --force) FORCE=true ;;
        *) echo "Unknown argument: $arg" >&2; exit 1 ;;
    esac
done

# Baselines pin the base image version; warn if one of them refers to another version.
if grep -l "$IMAGE" */Dockerfile | xargs grep -L "$IMAGE:$VERSION" | grep -v '^impostors-method/' ; then
    echo "Warning: the Dockerfiles above do not use $IMAGE:$VERSION" >&2
fi

if ! $PUSH; then
    docker build --build-arg VERSION="$VERSION" -t "$IMAGE:$VERSION" -t "$IMAGE:latest" -f impostors-method/Dockerfile .
    echo "Built $IMAGE:$VERSION and :latest locally (not pushed)."
    exit 0
fi

# Never silently replace a published version: submissions built on it would change.
if docker buildx imagetools inspect "$IMAGE:$VERSION" >/dev/null 2>&1 && ! $FORCE; then
    echo "$IMAGE:$VERSION already exists on ghcr.io. Bump the version in pyproject.toml and" >&2
    echo "pan27_impostors/__init__.py (and in the baseline Dockerfiles), or pass --force to overwrite it." >&2
    exit 1
fi

# Multi-platform images need a docker-container builder (the default docker driver cannot build them).
docker buildx inspect "$BUILDER" >/dev/null 2>&1 || docker buildx create --name "$BUILDER" --driver docker-container
docker buildx build --builder "$BUILDER" --platform "$PLATFORMS" --build-arg VERSION="$VERSION" \
    -t "$IMAGE:$VERSION" -t "$IMAGE:latest" -f impostors-method/Dockerfile --push .

echo "Pushed $IMAGE:$VERSION and :latest ($PLATFORMS)."
echo "First push only: make the package public at https://github.com/orgs/pan-webis-de/packages/container/package/pan27-impostors-method"
echo "(Package settings > Danger Zone > Change visibility)."
