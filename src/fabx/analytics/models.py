"""Versioned Isolation Forest fit shared by investigation and evaluator registration."""

import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def fit_clean_model(
    matrix: np.ndarray[Any, Any], features: list[str]
) -> tuple[Any, str]:
    """Fit to clean standardized trace features and derive the model identity from the inputs."""
    from sklearn import __version__
    from sklearn.ensemble import IsolationForest

    configuration = {
        "features": features, "sklearn": __version__, "n_estimators": 64,
        "random_state": 42, "contamination": "auto",
    }
    version = hashlib.sha256(
        matrix.tobytes() + json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()[:16]
    model = IsolationForest(n_estimators=64, random_state=42, contamination="auto", n_jobs=1)
    model.fit(matrix)
    return model, version


def train_models(
    root: Path, rows: list[tuple[Any, ...]], baseline_end: datetime
) -> list[dict[str, Any]]:
    """Persist models fitted only to the reference interval and optionally register them."""
    import joblib

    trace_features: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for chamber, trace, metric, z, when in rows:
        if when < baseline_end:
            trace_features[chamber].setdefault(trace, {})[metric] = z
    registered = []
    for chamber, traces in sorted(trace_features.items()):
        features = sorted({metric for values in traces.values() for metric in values})
        complete = [values for values in traces.values() if len(values) == len(features)]
        if len(complete) < 10:
            continue
        matrix = np.array([[values[metric] for metric in features] for values in complete])
        model, version = fit_clean_model(matrix, features)
        path = root / "models" / chamber / version
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path / "isolation_forest.joblib")
        metadata = {"chamber_id": chamber, "model_version": version,
                    "features": features, "training_traces": len(complete),
                    "baseline_end": baseline_end.isoformat()}
        if os.environ.get("FABX_MLFLOW_TRACKING_URI"):
            import mlflow
            import mlflow.sklearn
            import sklearn

            mlflow.set_tracking_uri(os.environ["FABX_MLFLOW_TRACKING_URI"])
            mlflow.set_experiment("fab-trace-models")
            with mlflow.start_run(tags={"model_version": version, "chamber": chamber}):
                mlflow.log_params(metadata)
                info = mlflow.sklearn.log_model(
                    model, name="isolation_forest",
                    registered_model_name=f"fabx-{chamber}",
                    input_example=matrix[:2], serialization_format="cloudpickle",
                    pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
                )
                metadata["mlflow_model_uri"] = info.model_uri
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        registered.append(metadata)
    return registered
