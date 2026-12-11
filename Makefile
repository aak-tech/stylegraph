.PHONY: install sample demo test serve up

install:
	pip install -e ".[dev]"

sample:            ## generate synthetic sample data (no Kaggle needed)
	python data/sample/generate_sample.py

demo: sample       ## run the full pipeline end-to-end on sample data
	python scripts/demo.py

test:
	pytest tests/ -q

serve:             ## single-process gateway serving all APIs
	uvicorn stylegraph.gateway:app --host 0.0.0.0 --port 8000

up:                ## full infra (Milvus, ES, Redis, Kafka, MLflow, Prometheus, Grafana)
	docker compose up -d
