"""Optional experiment tracking from the evaluator process."""

import os
from pathlib import Path
from typing import Any


def track_evaluation(directory: Path, summary: dict[str, Any]) -> None:
    """Log benchmark results to an explicitly configured MLflow store."""
    uri = os.environ.get("FABX_MLFLOW_TRACKING_URI")
    if not uri:
        return
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    name = "fab-excursion-benchmark"
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    for agent, metrics in summary["agents"].items():
        run = client.create_run(experiment_id, tags={"agent": agent, "split": summary["split"]})
        run_id = run.info.run_id
        try:
            for field in ("fab_hash", "benchmark_hash", "source_hash", "index_hash", "version", "repeats"):
                if summary.get(field) is not None:
                    client.log_param(run_id, field, summary[field])
            client.log_param(run_id, "model", summary["models"][agent])
            for metric, value in metrics.items():
                if isinstance(value, (float, int)):
                    client.log_metric(run_id, metric, value)
            for metric, value in metrics["rates"].items():
                if value["rate"] is not None:
                    client.log_metric(run_id, metric, value["rate"])
            for artifact in ("results.json", "summary.json", "leaderboard.md"):
                client.log_artifact(run_id, str(directory / artifact))
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
