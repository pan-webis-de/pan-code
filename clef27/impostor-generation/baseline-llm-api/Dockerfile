# Needs access to the LLM API during the run. To run it locally:
# docker run --rm -e OPENAI_API_KEY -e IMPOSTOR_CACHE_DIR=/runs/cache -v "$PWD/runs:/runs" <image> \
#     impostor-cli run LLMApiImpostorGenerator /spot-check-dataset /runs/llm-api/run
# For another API, pass -e IMPOSTOR_BASE_URL -e IMPOSTOR_MODEL -e IMPOSTOR_API_KEY instead of OPENAI_API_KEY.
# The base image contains impostor-cli and /spot-check-dataset.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# the approach itself: makes LLMApiImpostorGenerator available to impostor-cli
COPY pyproject.toml requirements.txt llm_api_impostor_generator.py llm_api_client.py /opt/approach/
RUN pip3 install --no-cache-dir --no-deps /opt/approach

# TIRA command (if TIRA allows access to the API, with the variables above forwarded):
# impostor-cli run LLMApiImpostorGenerator $inputDataset $outputDir
