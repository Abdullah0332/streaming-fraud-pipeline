FROM python:3.15-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home app && mkdir /models && chown app /models
USER app
ENV MODEL_PATH=/models/model.joblib

CMD ["python", "-m", "fraud_pipeline.consumer"]
