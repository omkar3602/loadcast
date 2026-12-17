"""MLflow tracking and model registry in a local SQLite file. The model in use carries the alias "champion"."""
import json
import os
import pickle
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

ROOT = Path(__file__).parents[1]
NAME = "loadcast"
URI = os.environ.get("LC_MLFLOW", f"sqlite:///{ROOT}/.local/mlflow.db")
mlflow.set_tracking_uri(URI)
mlflow.set_registry_uri(URI)


def client():
    return mlflow.MlflowClient()


def experiment(name):
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / ".local/mlruns" / name).as_uri())
    mlflow.set_experiment(name)


def register(model, info: dict) -> str:
    """Logs the fitted model in the active run and makes it champion. Returns its version."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "model.pkl").write_bytes(pickle.dumps(model))
        (Path(d) / "info.json").write_text(json.dumps(info, indent=1))
        mlflow.log_artifacts(d, "model")
    c, run = client(), mlflow.active_run()
    try:
        c.create_registered_model(NAME)
    except mlflow.exceptions.MlflowException:
        pass
    v = c.create_model_version(NAME, f"{run.info.artifact_uri}/model", run.info.run_id)
    c.set_registered_model_alias(NAME, "champion", v.version)
    return str(v.version)


def champion():
    """(model, info, version) or None. Only ever opens models this project saved itself."""
    try:
        v = client().get_model_version_by_alias(NAME, "champion")
    except mlflow.exceptions.MlflowException:
        return None
    folder = Path(mlflow.artifacts.download_artifacts(v.source))
    return pickle.loads((folder / "model.pkl").read_bytes()), json.loads((folder / "info.json").read_text()), str(v.version)
