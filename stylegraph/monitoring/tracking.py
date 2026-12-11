"""MLflow experiment tracking wrapper — no-ops gracefully when MLflow isn't
installed/configured so training scripts run anywhere unchanged."""
from __future__ import annotations

from contextlib import contextmanager

from stylegraph.config import settings


@contextmanager
def track_run(experiment: str, params: dict, run_name: str | None = None):
    logged: dict = {"params": params, "metrics": {}}
    try:
        import mlflow

        if settings.mlflow_uri:
            mlflow.set_tracking_uri(settings.mlflow_uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            yield lambda m: (logged["metrics"].update(m), mlflow.log_metrics(m))
    except Exception:
        yield lambda m: logged["metrics"].update(m)
    finally:
        print(f"[tracking] {experiment}: {logged['metrics']}")
