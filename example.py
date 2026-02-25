# Wine Quality Multi-Model MLflow Logging

import warnings
import sys
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

import mlflow
import mlflow.sklearn
from urllib.parse import urlparse
import logging

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

# Define models
models = {
    "LinearRegression": LinearRegression(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForestClassifier": RandomForestClassifier(),
    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "SVC": SVC()
}

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Load dataset
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    try:
        data = pd.read_csv(csv_url, sep=";")
        # Convert to binary classification
        data["quality"] = data["quality"].apply(lambda x: 1 if x >= 6 else 0)
    except Exception as e:
        logger.exception("Dataset load failed: %s", e)

    # Train-test split
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train["quality"]
    test_y = test["quality"]

    # Set MLflow tracking URI (local server)
    #mlflow.set_tracking_uri("http://127.0.0.1:5000")

    # Loop through models
for model_name, model in models.items():
    with mlflow.start_run(run_name=model_name):

        try:
            # Train
            model.fit(train_x, train_y)

            # Predict
            preds = model.predict(test_x)

            # Convert regression output to class
            if model_name == "LinearRegression":
                preds = np.round(preds)

            acc = accuracy_score(test_y, preds)
            print(f"{model_name} Accuracy: {acc:.4f}")

            # Log params & metrics
            mlflow.log_param("model_name", model_name)
            mlflow.log_metric("accuracy", acc)

            # 🔥 THIS saves model artifacts
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model"
            )

            print(f"{model_name} logged successfully!")

        except Exception as e:
            print(f"Error in {model_name}: {e}")