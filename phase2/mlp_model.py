import os
import sys
import pandas as pd
import numpy as np

current_dir = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from student_project.student_project import load_data, preprocess_data

def run_mlp():
    df = load_data("datasets/student-mat.csv")
    df_processed = preprocess_data(df)
    X = df_processed.drop(columns=["at_risk"])
    y = df_processed["at_risk"]
    # split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # train
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42)

    mlp_model.fit(X_train, y_train)
    y_pred = mlp_model.predict(X_val)
    y_prob = mlp_model.predict_proba(X_val)[:, 1]
    f1 = f1_score(y_val, y_pred)
    roc = roc_auc_score(y_val, y_prob)
    print("=== MLP Classifier ===")
    print("F1:", f1)
    print("ROC-AUC:", roc)

if __name__ == "__main__":
    run_mlp()