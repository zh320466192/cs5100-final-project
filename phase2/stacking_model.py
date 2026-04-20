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
from sklearn.linear_model import LogisticRegression
from student_project.student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest


def run_stacking():
    # load full dataset
    df = load_data("datasets/student-mat.csv")
    df_processed = preprocess_data(df)
    X = df_processed.drop(columns=["at_risk"])
    y = df_processed["at_risk"]

    # split data
    X_train_full, X_val, y_train_full, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # split train part again for stacking
    X_base, X_meta, y_base, y_meta = train_test_split(X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full)

    # base model 1: gradient boosting
    gb_model = train_gb_pipeline(X_base, y_base)
    gb_meta_prob = gb_model.predict_proba(X_meta)[:, 1]
    gb_val_prob = gb_model.predict_proba(X_val)[:, 1]

    # base model 2: random forest from phase 1
    rf_model = RandomForest(n_estimators=10, max_depth=None, random_state=42)
    rf_model.fit(X_base, y_base)
    rf_meta_pred = rf_model.predict(X_meta)
    rf_val_pred = rf_model.predict(X_val)

    # base model 3: logistic regression
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_base, y_base)
    lr_meta_prob = lr_model.predict_proba(X_meta)[:, 1]
    lr_val_prob = lr_model.predict_proba(X_val)[:, 1]

    # build meta features
    meta_X_train = pd.DataFrame({"gb_prob": gb_meta_prob, "rf_pred": rf_meta_pred, "lr_prob": lr_meta_prob})
    meta_X_val = pd.DataFrame({"gb_prob": gb_val_prob, "rf_pred": rf_val_pred, "lr_prob": lr_val_prob})
    meta_model = LogisticRegression(max_iter=1000, random_state=42)
    meta_model.fit(meta_X_train, y_meta)
    y_pred_stack = meta_model.predict(meta_X_val)
    y_prob_stack = meta_model.predict_proba(meta_X_val)[:, 1]
    f1_stack = f1_score(y_val, y_pred_stack)
    roc_stack = roc_auc_score(y_val, y_prob_stack)
    print("=== Stacking Model ===")
    print("F1:", f1_stack)
    print("ROC-AUC:", roc_stack)

if __name__ == "__main__":
    run_stacking()