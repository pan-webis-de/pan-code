# For HuggingFaceEndpointImpostorGenerator on TIRA: serves the model and runs the approach in one container, without internet access.
# OpenAIImpostorGenerator needs internet access and therefore cannot run on TIRA.
FROM nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

RUN apt-get update \
	&& apt-get install -y --no-install-recommends python3 python3-pip \
	&& rm -rf /var/lib/apt/lists/*

# impostor-cli and /spot-check-dataset from the base image (GPU base images cannot build FROM it)
COPY --from=ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0 /opt/impostors-method /opt/impostors-method
COPY --from=ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0 /spot-check-dataset /spot-check-dataset

# the client (requirements.txt) and the server (transformers)
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir --break-system-packages /opt/impostors-method -r /tmp/requirements.txt \
		"transformers[serving]>=5.27" accelerate torch \
	&& rm /tmp/requirements.txt

# models are mounted by TIRA (--mount-hf-model), no downloads at runtime
ENV HF_HUB_OFFLINE=1

# the approach itself: makes HuggingFaceEndpointImpostorGenerator available to impostor-cli
COPY pyproject.toml requirements.txt hugging_face_endpoint_impostor_generator.py openai_impostor_generator.py \
	baseline_llm_endpoint.py /opt/approach/
RUN pip3 install --no-cache-dir --no-deps --break-system-packages /opt/approach
COPY serve-and-run.sh /usr/local/bin/serve-and-run.sh

# TIRA command:
# serve-and-run.sh $inputDataset $outputDir
