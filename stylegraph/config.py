"""Central config. Every backend is optional: if the client library or the
service is unreachable, code falls back to an in-memory implementation so the
whole platform runs on a laptop with zero infra. Set env vars to point at
real services (docker-compose provides them all)."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()  # reads .env from the working directory; real env vars win
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    milvus_uri: str = os.getenv("MILVUS_URI", "")            # e.g. http://localhost:19530
    elasticsearch_url: str = os.getenv("ES_URL", "")          # e.g. http://localhost:9200
    redis_url: str = os.getenv("REDIS_URL", "")               # e.g. redis://localhost:6379
    kafka_bootstrap: str = os.getenv("KAFKA_BOOTSTRAP", "")   # e.g. localhost:9092
    mlflow_uri: str = os.getenv("MLFLOW_URI", "")             # e.g. http://localhost:5000
    data_dir: str = os.getenv("STYLEGRAPH_DATA", "data")
    embedding_dim: int = int(os.getenv("EMBED_DIM", "512"))
    clip_model: str = os.getenv("CLIP_MODEL", "ViT-B-32")
    clip_pretrained: str = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")


settings = Settings()
