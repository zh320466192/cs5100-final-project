# student_project/student_project.py
"""
Student starter (broken by design) for CS5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is not None:
        if "mini" in path:
            return pd.read_csv(path)
        else:
            return pd.read_csv(path, sep=";")
    
    paths = ["student-mat-mini.csv", os.path.join("datasets", "student-mat-mini.csv"),
        "student-mat.csv", os.path.join("datasets", "student-mat.csv"),]
    
    for one_path in paths:
        if os.path.exists(one_path):
            if "mini" in one_path:
                return pd.read_csv(one_path)
            else:
                return pd.read_csv(one_path, sep=";")
    raise FileNotFoundError("Cannot find student dataset file.")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    result = {"mean_G3": df["G3"].mean(), "median_absences": df["absences"].median()}
    return result

def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    corr_df = df.corr(numeric_only=True)
    return corr_df

def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()
    df["at_risk"] = (df["G3"] < 10).astype(int)
    df = df.drop(columns=["G1", "G2", "G3"])
    df = df.fillna(0)
    df = pd.get_dummies(df, dtype=int)
    for col in df.columns:
        if col == "at_risk":
            continue
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val != min_val:
            df[col] = (df[col] - min_val) / (max_val - min_val)
        else:
            df[col] = 0
    return df

# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import GradientBoostingClassifier

    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train cannot be none")
    if isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train)

    numeric_cols = list(X_train.columns)
    preprocessor = ColumnTransformer(transformers=[("num", MinMaxScaler(), numeric_cols)], remainder="drop")
    model = Pipeline([("preprocessor", preprocessor), ("classifier", GradientBoostingClassifier(random_state=42))])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.default_label = 0

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()
        if isinstance(y, list):
            y = np.array(y)
        if len(y) == 0:
            self.tree = None
            self.default_label = 0
            return

        self.default_label = Counter(y).most_common(1)[0][0]
        best_feature = None
        best_threshold = None
        best_score = float("inf")
        n_rows, n_cols = X.shape
        
        for col in range(n_cols):
            values = X[:, col]
            threshold = values.mean()
            left_mask = values <= threshold
            right_mask = values > threshold
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            y_left = y[left_mask]
            y_right = y[right_mask]

            def gini(arr):
                counts = Counter(arr)
                total = len(arr)
                res = 1.0
                for c in counts.values():
                    p = c / total
                    res -= p * p
                return res

            score = (len(y_left)/len(y))*gini(y_left) + (len(y_right)/len(y))*gini(y_right)
            if score < best_score:
                best_score = score
                best_feature = col
                best_threshold = threshold
        if best_feature is None:
            self.tree = None
            return

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold
        left_label = Counter(y[left_mask]).most_common(1)[0][0]
        right_label = Counter(y[right_mask]).most_common(1)[0][0]
        self.tree = {"feature": best_feature,
            "threshold": best_threshold,
            "left_label": left_label,
            "right_label": right_label}

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        result = []
        for row in X:
            if self.tree is None:
                result.append(self.default_label)
                continue
            if row[self.tree["feature"]] <= self.tree["threshold"]:
                result.append(self.tree["left_label"])
            else:
                result.append(self.tree["right_label"])
        return np.array(result)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()
        if isinstance(y, list):
            y = np.array(y)

        n_rows = len(X)
        if self.sample_size is None:
            sample_size = n_rows
        else:
            sample_size = self.sample_size

        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for i in range(self.n_estimators):
            sample_index = rng.choice(n_rows, size=sample_size, replace=True)
            X_sample = X[sample_index]
            y_sample = y[sample_index]
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if len(self.trees) == 0:
            return np.array([])
        
        all_preds = []
        for tree in self.trees:
            pred = tree.predict(X)
            all_preds.append(pred)

        all_preds = np.array(all_preds)
        final_pred = []
        for j in range(all_preds.shape[1]):
            votes = all_preds[:, j]
            final_pred.append(Counter(votes).most_common(1)[0][0])
        return np.array(final_pred)
