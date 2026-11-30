# The base image contains the Impostors Method (impostors-method CLI) and /spot-check-dataset.
# Build the index first (see README.md); it is copied into the image.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.2.0

RUN apt-get update \
	&& apt-get install -y --no-install-recommends default-jre-headless \
	&& rm -rf /var/lib/apt/lists/*
# Pinned Terrier versions: PyTerrier never asks Maven for the latest version, so the container runs offline
ENV JAVA_HOME=/usr/lib/jvm/default-java PYTERRIER_HOME=/opt/pyterrier \
	TERRIER_VERSION=5.11 TERRIER_HELPER_VERSION=0.0.8

# Terrier's jars are downloaded at build time (pt.java.init)
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt \
	&& python3 -c "import pyterrier as pt; pt.java.init()"

COPY index /index
COPY generator.py /generator.py

# TIRA command:
# impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0
