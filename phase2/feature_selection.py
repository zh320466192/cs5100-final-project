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
from student_project.student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest


def select_top_features(df, target_col="at_risk", k=20):
    corr = df.corr(numeric_only=True)
    target_corr = corr[target_col].abs().sort_values(ascending=False)
    selected_features = target_corr.index[1:k+1]
    return list(selected_features)

def run_feature_selection():
    df = load_data("datasets/student-mat.csv")
    df_processed = preprocess_data(df)
    # Feature selection
    selected_cols = select_top_features(df_processed, k=20)
    X = df_processed[selected_cols]
    y = df_processed["at_risk"]
    print("Selected features:", selected_cols)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Gradient Boosting
    gb_model = train_gb_pipeline(X_train, y_train)
    y_pred_gb = gb_model.predict(X_val)
    if hasattr(gb_model, "predict_proba"):
        y_prob_gb = gb_model.predict_proba(X_val)[:, 1]
    else:
        y_prob_gb = y_pred_gb

    f1_gb = f1_score(y_val, y_pred_gb)
    roc_gb = roc_auc_score(y_val, y_prob_gb)
    print("\n=== GB with Feature Selection ===")
    print("F1:", f1_gb)
    print("ROC-AUC:", roc_gb)

    # Random Forest
    rf_model = RandomForest(n_estimators=10, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_val)
    f1_rf = f1_score(y_val, y_pred_rf)
    try:
        roc_rf = roc_auc_score(y_val, y_pred_rf)
    except:
        roc_rf = None
    print("\n=== RF with Feature Selection ===")
    print("F1:", f1_rf)
    print("ROC-AUC:", roc_rf)

if __name__ == "__main__":
    run_feature_selection()