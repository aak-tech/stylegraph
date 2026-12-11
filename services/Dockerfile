FROM python:3.12-slim
# libgomp1: OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml .
COPY stylegraph/ stylegraph/
COPY data/sample/ data/sample/
# base deps + uvicorn + backend clients (Milvus/ES/Redis/Kafka/MLflow);
# torch/open_clip deliberately excluded to keep the image small — the
# embedder falls back to the histogram implementation inside the container
RUN pip install --no-cache-dir . uvicorn pymilvus "elasticsearch>=8.13,<9" redis confluent-kafka mlflow-skinny
EXPOSE 8000
CMD ["uvicorn", "stylegraph.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
