"""CartVista churn training WITH MLflow experiment tracking."""

import argparse
import hashlib
import pathlib

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score
)


TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "cartvista-churn"


def build_model(kind, args):

    if kind == "logreg":
        return LogisticRegression(
            C=args.C,
            max_iter=1000
        )

    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42
        )

    raise ValueError(
        f"unknown model kind: {kind}"
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        choices=["logreg", "rf"],
        required=True
    )

    ap.add_argument(
        "--C",
        type=float,
        default=1.0
    )

    ap.add_argument(
        "--n-estimators",
        type=int,
        default=100
    )

    ap.add_argument(
        "--max-depth",
        type=int,
        default=6
    )

    args = ap.parse_args()

    # Configure MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # Load data
    df = pd.read_csv("churn_data.csv")

    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    with mlflow.start_run(
        run_name=f"{args.model}-run"
    ):

        # --------------------------------
        # 1. Log WHAT we are about to do
        # --------------------------------

        mlflow.log_param(
            "model_kind",
            args.model
        )

        if args.model == "logreg":

            mlflow.log_param(
                "C",
                args.C
            )

        else:

            mlflow.log_params({
                "n_estimators":
                    args.n_estimators,

                "max_depth":
                    args.max_depth
            })

        # Calculate dataset fingerprint
        data_md5 = hashlib.md5(
            pathlib.Path(
                "churn_data.csv"
            ).read_bytes()
        ).hexdigest()[:10]

        mlflow.log_param(
            "data_fingerprint",
            data_md5
        )

        # --------------------
        # 2. Train the model
        # --------------------

        model = build_model(
            args.model,
            args
        )

        model.fit(
            X_tr,
            y_tr
        )

        # ------------------------
        # 3. Calculate metrics
        # ------------------------

        proba = model.predict_proba(
            X_te
        )[:, 1]

        preds = model.predict(
            X_te
        )

        auc = roc_auc_score(
            y_te,
            proba
        )

        accuracy = accuracy_score(
            y_te,
            preds
        )

        f1 = f1_score(
            y_te,
            preds
        )

        # Log metrics to MLflow
        mlflow.log_metrics({
            "test_auc": auc,
            "test_accuracy": accuracy,
            "test_f1": f1
        })

        # --------------------------
        # 4. Log trained model
        # --------------------------

        mlflow.sklearn.log_model(
            model,
            artifact_path="model"
        )

        run = mlflow.active_run().info

        print(
            f"Logged run "
            f"{run.run_id[:8]} "
            f"auc={auc:.4f}"
        )


if __name__ == "__main__":
    main()
    