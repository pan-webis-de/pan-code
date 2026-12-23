# The base image contains impostor-cli and /spot-check-dataset.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# the approach itself: makes RandomWordsImpostorGenerator available to impostor-cli
COPY pyproject.toml requirements.txt random_words_impostor_generator.py /opt/approach/
RUN pip3 install --no-cache-dir --no-deps /opt/approach

# TIRA command:
# impostor-cli run RandomWordsImpostorGenerator $inputDataset $outputDir
