# Base image for submissions and TIRA evaluator: the Impostors Method + the spot-check dataset.
# Build and push it with ./impostors-method/build-docker.sh (tags it with the version from pyproject.toml).
FROM python:3.12-slim

ARG VERSION=dev
# The source label links the package on ghcr.io to the pan-code repository (README, access permissions).
LABEL org.opencontainers.image.source="https://github.com/pan-webis-de/pan-code" \
      org.opencontainers.image.url="https://github.com/pan-webis-de/pan-code/tree/master/clef27/impostor-generation" \
      org.opencontainers.image.description="Impostors Method and evaluator for the PAN'27 Impostor Generation task" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

COPY impostors-method /opt/impostors-method
RUN pip3 install --no-cache-dir /opt/impostors-method

COPY spot-check-dataset/pairs.jsonl spot-check-dataset/truth.jsonl /spot-check-dataset/

# TIRA evaluator command:
# impostors-method evaluate --pairs $inputDataset/pairs.jsonl --truth $inputDataset/truth.jsonl --run $inputRun --output-directory $outputDir --jobs 0
