# The base image contains the Impostors Method (impostors-method CLI) and /spot-check-dataset.
FROM ghcr.io/pan-webis-de/pan27-impostors-method:0.2.0

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

COPY generator.py /generator.py

# TIRA command:
# impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0
