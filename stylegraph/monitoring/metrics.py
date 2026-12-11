"""Prometheus instrumentation for the FastAPI services + model-quality gauges
(search CTR proxy, recommendation catalog coverage). /metrics is scraped by
the Prometheus container in docker-compose; Grafana dashboards sit on top."""
from __future__ import annotations

import time

from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

REQUEST_LATENCY = Histogram("stylegraph_request_latency_seconds",
                            "API latency", ["endpoint"])
REQUEST_COUNT = Counter("stylegraph_requests_total",
                        "API request count", ["endpoint", "status"])
SEARCH_CTR = Gauge("stylegraph_search_ctr_proxy",
                   "Clicks / searches proxy for search quality")
REC_COVERAGE = Gauge("stylegraph_rec_catalog_coverage",
                     "Fraction of catalog appearing in recommendations")
DRIFT_PSI = Gauge("stylegraph_feature_psi", "PSI per monitored feature", ["feature"])


def instrument(app):
    @app.middleware("http")
    async def _metrics_middleware(request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        endpoint = request.url.path
        REQUEST_LATENCY.labels(endpoint).observe(time.perf_counter() - start)
        REQUEST_COUNT.labels(endpoint, str(response.status_code)).inc()
        return response

    @app.get("/metrics")
    def metrics():
        from fastapi import Response
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
