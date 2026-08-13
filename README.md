# CartVista MLOps - Lab 1

BITS Pilani M.Tech AI & ML  
Subject: MLOps  
Lab Experiment 1: Experiment Tracking and Model Registry with MLflow

## Objective

Implement MLflow-based experiment tracking and model registry
for a customer churn prediction model.

## Models

The project compares:

- Logistic Regression
- Random Forest

## Metrics

- AUC
- Accuracy
- F1 Score

## MLflow Components

- Experiment Tracking
- Parameters
- Metrics
- Artifacts
- Model Registry
- Model Versions
- Champion Alias

## Project Files

generate_data.py
    Generates synthetic churn dataset.

train_no_tracking.py
    Demonstrates model training without experiment tracking.

train_tracked.py
    Trains models and logs experiments using MLflow.

register_model.py
    Finds and registers the best model.

consume_model.py
    Loads the registered champion model and performs prediction.

## Install

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt