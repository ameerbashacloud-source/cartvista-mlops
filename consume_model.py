"""A downstream consumer: load the champion by alias and score customers."""

import mlflow
import pandas as pd


mlflow.set_tracking_uri(
    "sqlite:///mlflow.db"
)


model = mlflow.pyfunc.load_model(
    "models:/cartvista-churn@champion"
)


batch = (
    pd.read_csv("churn_data.csv")
    .drop(columns=["churn"])
    .head(5)
)


scores = model.predict(batch)


for i, score in enumerate(scores):

    print(
        f"customer_{i:03d} "
        f"-> churn prediction: "
        f"{int(score)}"
    )
    