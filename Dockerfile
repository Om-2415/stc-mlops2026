# Training image: validates the data, prepares the split and trains the params.yaml model.
# build: docker build -t ai4i-train .
# run:   docker run --rm -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 ai4i-train
FROM python:3.11-slim

WORKDIR /app
COPY requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt

COPY params.yaml .
COPY scripts/ scripts/
COPY src/ src/

CMD ["sh", "-c", "python scripts/get_data.py && python src/validate.py && python src/prepare.py && python src/train.py"]
