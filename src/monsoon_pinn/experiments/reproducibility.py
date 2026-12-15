"""Experiment reproducibility tracker supporting MLflow (optional) and local JSON logs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from monsoon_pinn.utils.reproducibility import capture_environment


class ExperimentTracker:
    """Reproducible experiment metadata, hyperparameter, and metrics tracker.

    Uses MLflow when configured and installed; otherwise uses a transparent local JSON/JSONL store.
    """

    def __init__(
        self,
        experiment_name: str = "kerala_monsoon_pinn",
        output_dir: str | Path = "reports/experiments",
        backend: str = "local",
    ) -> None:
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.backend = backend.lower().strip()
        self._mlflow = None

        if self.backend == "mlflow":
            try:
                import mlflow  # type: ignore

                mlflow.set_experiment(experiment_name)
                self._mlflow = mlflow
            except ImportError:
                self.backend = "local"

    def record_run(
        self,
        run_name: str,
        configs: Mapping[str, Any],
        metrics: Mapping[str, Any],
        dataset_manifest: Optional[Mapping[str, Any]] = None,
        status: str = "completed",
    ) -> Path:
        """Persist full reproducible record of a run to disk (and MLflow if active)."""
        run_dir = self.output_dir / self.experiment_name / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "run_name": run_name,
            "experiment_name": self.experiment_name,
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "configs": dict(configs),
            "dataset_manifest": dict(dataset_manifest or {}),
            "metrics": dict(metrics),
            "environment": capture_environment(),
        }
        out_file = run_dir / "run_record.json"
        out_file.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

        if self._mlflow is not None:
            with self._mlflow.start_run(run_name=run_name):
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        self._mlflow.log_metric(k, float(v))
                self._mlflow.log_artifact(str(out_file))

        return out_file
