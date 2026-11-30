FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

RUN apt-get update \
	&& apt-get install -y --no-install-recommends python3 python3-pip \
	&& rm -rf /var/lib/apt/lists/*

# the Impostors Method and /spot-check-dataset from the base image (GPU base images cannot build FROM it)
COPY --from=ghcr.io/pan-webis-de/pan27-impostors-method:0.2.0 /opt/impostors-method /opt/impostors-method
COPY --from=ghcr.io/pan-webis-de/pan27-impostors-method:0.2.0 /spot-check-dataset /spot-check-dataset

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir --break-system-packages /opt/impostors-method -r /tmp/requirements.txt \
	&& rm /tmp/requirements.txt

# models are mounted by TIRA (--mount-hf-model), no downloads at runtime
ENV HF_HUB_OFFLINE=1

COPY generator.py /generator.py

# TIRA command:
# impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0
