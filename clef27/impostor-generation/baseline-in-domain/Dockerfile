# The base image contains impostor-cli and /spot-check-dataset.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# the approach itself: makes InDomainImpostorGenerator available to impostor-cli
COPY pyproject.toml requirements.txt in_domain_impostor_generator.py /opt/approach/
RUN pip3 install --no-cache-dir --no-deps /opt/approach

# TIRA command (the collection is the dataset itself):
# IMPOSTOR_COLLECTION=$inputDataset impostor-cli run InDomainImpostorGenerator $inputDataset $outputDir
