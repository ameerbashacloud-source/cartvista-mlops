"""Pick the best tracked run and make it the registered champion."""

import mlflow
from mlflow import MlflowClient


mlflow.set_tracking_uri(
    "sqlite:///mlflow.db"
)

MODEL_NAME = "cartvista-churn"


client = MlflowClient()

experiment = client.get_experiment_by_name(
    "cartvista-churn"
)

best = client.search_runs(
    [experiment.experiment_id],
    order_by=[
        "metrics.test_auc DESC"
    ],
    max_results=1
)[0]


print(
    f"Best run "
    f"{best.info.run_id[:8]} "
    f"auc="
    f"{best.data.metrics['test_auc']:.4f} "
    f"params="
    f"{best.data.params}"
)


model_version = mlflow.register_model(
    model_uri=
        f"runs:/{best.info.run_id}/model",

    name=MODEL_NAME
)


client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    model_version.version
)


print(
    f"Registered "
    f"{MODEL_NAME} "
    f"v{model_version.version} "
    f"and set alias @champion"
)