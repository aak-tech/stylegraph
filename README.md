# StyleGraph — Fashion Marketplace ML Platform

End-to-end marketplace ML platform covering the four e-commerce ML pillars in one system:

1. **Catalog digitization** — image → embedding (CLIP) → attribute prediction (category/color/pattern) → vector + structured stores
2. **Hybrid search** — BM25 lexical + vector semantic/visual search, fused with Reciprocal Rank Fusion, fraud-aware ranking
3. **Personalization** — two-tower retrieval → LightGBM re-ranking, with a streaming event bus for near-real-time feature updates
4. **Fraud/trust** — engineered behavioral features + gradient-boosted classifier behind a `/risk-score` API

All served through FastAPI with Prometheus metrics, MLflow tracking, and PSI/embedding drift checks that recommend retrains.

## Quickstart (zero infra — runs on any laptop)

```bash
pip install -e ".[dev]"
make demo   or python data/sample/generate_sample.py  # generates sample data, runs all 7 phases, prints lifecycle report
make test   or pytest tests/ -q  # 21 tests across every module
make serve  or uvicorn stylegraph.gateway:app --host 0.0.0.0 --port 8000 # gateway at :8000 — /search, /recommend/{user}, /risk-score/{item}, /metrics
```

Try it:
```bash
curl -X POST "localhost:8000/search?q=red+dress&top_k=5"
curl "localhost:8000/recommend/user_0001"
curl "localhost:8000/risk-score/item_0007"
curl -X POST "localhost:8000/search" -F "image=@data/sample/images/item_0000.png"
```

## Production mode

```bash
docker compose up -d        # Milvus, Elasticsearch, Redis, Kafka, MLflow, Prometheus, Grafana
pip install -e ".[prod]"    # pymilvus, elasticsearch, redis, kafka, mlflow, open_clip, torch
export MILVUS_URI=http://localhost:19530 ES_URL=http://localhost:9200 \
       REDIS_URL=redis://localhost:6379 KAFKA_BOOTSTRAP=localhost:9092 \
       MLFLOW_URI=http://localhost:5000
```

**Every backend is a swap, not a rewrite.** Each store/index/bus is behind a small interface with two implementations: a production client (Milvus, ES, Redis, Kafka, MLflow, CLIP) and an in-memory fallback with identical behavior. Config decides which loads; business logic and tests never change. This is also why CI needs no containers.

## Real datasets

```bash
pip install kaggle                          # + ~/.kaggle/kaggle.json
python data/ingest/download_kaggle.py      # pins SHA-256 checksums to data/DATA_VERSIONS.json
```
- **Fashion Product Images (small)** — catalog digitization + visual search (~44K images with attribute labels)
- **H&M Personalized Fashion Recommendations** — real user–item transactions for the recommender (accept competition rules on Kaggle first)

The bundled `data/sample/` generator produces the same schema (catalog with images, users with category/price-band affinity, transactions that follow those affinities 70% of the time), so every service runs unchanged on either source. Adapters mapping the Kaggle column names to this schema are the one piece of glue to write when switching.

## Repo layout

```
stylegraph/
  stores/       vector_store (Milvus | in-memory), feature_store (Redis+Parquet | in-memory)
  catalog/      embedder (CLIP | histogram fallback), attribute_head, pipeline
  search/       lexical (ES | rank_bm25), fusion (RRF), engine (hybrid + risk downweighting)
  recsys/       two_tower (NumPy trainer + PyTorch reference), reranker (LightGBM), events (Kafka | in-memory)
  fraud/        features (price dev, posting velocity, perceptual-hash dup, account ratio),
                synthetic_labels (documented injection), model (LightGBM)
  monitoring/   drift (PSI + embedding centroid), metrics (Prometheus), tracking (MLflow)
  gateway.py    single deployable FastAPI app (per-service containers via services/Dockerfile)
data/ingest/    Kaggle downloader with checksum pinning, data quality checks
scripts/demo.py end-to-end lifecycle run
tests/          21 tests: quality checks, stores, embedders, RRF, two-tower, reranker, fraud, drift, full API
```

## Honest limitations (read before presenting this)

- **Fraud labels are synthetic.** No public resale-fraud dataset exists, so `fraud/synthetic_labels.py` injects three documented patterns (price anomaly, duplicate-image repost, burst account). Reported precision/recall measure recovery of the simulation, not real-world fraud performance. The transferable value is the feature engineering and serving pipeline.
- **The fallback embedder is not CLIP.** The dependency-free histogram embedder makes the pipeline runnable/testable anywhere, and its demo numbers show exactly what you'd expect from a color histogram: color accuracy ~1.0, category ~chance (shape is invisible to it). With `open_clip` installed, `get_embedder()` returns real CLIP and all attributes become learnable — that's the number to report.
- **NumPy two-tower is ID-only.** It's mathematically the same objective as the torch version and trains instantly, but can't represent cold-start items. `two_tower_torch.py` is the feature-based production path.
- **Pandas, not Spark.** At 44K items / 30M H&M transactions, Polars/pandas on one machine is honestly sufficient; claiming Spark here would be resume-driven architecture. The pipeline is columnar and would port to Spark if data outgrew a single node.
- **docker-compose, not Kubernetes.** Compose demonstrates the service topology; K8s (with HPA on the search/recsys pods) is the stated production next step.

## Monitoring & retraining story

`/metrics` exposes latency histograms, request counters, a search-CTR proxy and recommendation catalog-coverage gauges (Prometheus scrapes it; Grafana on :3000). `monitoring/drift.py` computes PSI per feature (alert > 0.25) and embedding-centroid drift (alert > 0.10); `drift_report()["retrain_recommended"]` is the documented retrain trigger — wire it to a scheduled job that kicks off the training scripts and logs the run to MLflow.
