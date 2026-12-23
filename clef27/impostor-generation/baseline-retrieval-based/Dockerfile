# Needs internet access during the run (ChatNoir API), so this image cannot run on TIRA. To run it locally:
# docker run --rm -e CHATNOIR_KEY -v "$PWD/runs:/runs" <image> \
#     impostor-cli run RetrievalBasedImpostorGenerator /spot-check-dataset /runs/retrieval/run
# The base image contains impostor-cli and /spot-check-dataset.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# the approach itself: makes RetrievalBasedImpostorGenerator available to impostor-cli
COPY pyproject.toml requirements.txt retrieval_based_impostor_generator.py chatnoir_client.py /opt/approach/
RUN pip3 install --no-cache-dir --no-deps /opt/approach
