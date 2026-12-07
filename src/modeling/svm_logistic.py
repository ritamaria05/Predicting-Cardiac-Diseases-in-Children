"""
Support Vector Machine (SVM) and logistic regression as predictive models, on the
same split, variables and metrics as the decision tree and random forest
(train_test_rf.py), so all models can be compared.

Each model has two versions: with and without the exam findings (sopro, b2, pulsos).

Run from the project root:
    python src/modeling/svm_logistic.py              # both models
    python src/modeling/svm_logistic.py --model svm
    python src/modeling/svm_logistic.py --model logistic
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from prepare_split import (ROOT, RANDOM_STATE, MODEL_NUMERICAL, MODEL_CATEGORICAL,
                           EXAM_FEATURES, load_splits)


def build_svm_preprocessor(num_cols, cat_cols):
    """Same as build_preprocessor() in prepare_split.py, plus scaling of the
    numerical variables: SVM works with distances, so every variable must be
    on the same scale (trees did not need this)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
                             remainder="drop")


def evaluate(name, search, X_test, y_test):
    """Same columns as evaluate_classifier() in train_test_rf.py.
    Both models give a decision score (SVC has no probabilities by default);
    the ROC and PR AUC only need the ranking, so the score works directly."""
    best = search.best_estimator_
    score = best.decision_function(X_test)
    y_pred = best.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "model": name,
        "cv_roc_auc_mean": round(search.best_score_, 4),
        "cv_roc_auc_std": round(search.cv_results_["std_test_score"][search.best_index_], 4),
        "test_roc_auc": round(roc_auc_score(y_test, score), 4),
        "test_pr_auc": round(average_precision_score(y_test, score), 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall_sensitivity": round(recall_score(y_test, y_pred), 4),
        "test_specificity": round(tn / (tn + fp), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "best_params": str(search.best_params_),
    }


# model -> (estimator, hyperparameter grid)
MODELS = {
    "SVM": (
        SVC(),
        [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10],
             "clf__class_weight": [None, "balanced"]},
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1],
             "clf__class_weight": [None, "balanced"]},
        ],
    ),
    # C = inverse of the regularization strength (small C = simpler model)
    "Logistic regression": (
        LogisticRegression(max_iter=5000),
        [{"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]}],
    ),
}


def tune(name, estimator, grid, num_cols, cat_cols, X_train, y_train, X_test, y_test):
    pipe = Pipeline([
        ("prep", build_svm_preprocessor(num_cols, cat_cols)),
        ("clf", estimator),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    print(f"Tuning {name} (5-fold stratified CV)...")
    search.fit(X_train[num_cols + cat_cols], y_train)
    return evaluate(name, search, X_test[num_cols + cat_cols], y_test)


def main():
    parser = argparse.ArgumentParser(description="SVM and logistic regression classifiers.")
    parser.add_argument("--model", choices=("both", "svm", "logistic"), default="both")
    choice = parser.parse_args().model
    names = {"both": ["SVM", "Logistic regression"], "svm": ["SVM"],
             "logistic": ["Logistic regression"]}[choice]

    X_train, y_train, X_test, y_test = load_splits()
    cat_no_exam = [c for c in MODEL_CATEGORICAL if c not in EXAM_FEATURES]

    rows = []
    for name in names:
        estimator, grid = MODELS[name]
        rows.append(tune(name, estimator, grid, MODEL_NUMERICAL, MODEL_CATEGORICAL,
                         X_train, y_train, X_test, y_test))
        rows.append(tune(f"{name} (no exam findings)", estimator, grid, MODEL_NUMERICAL,
                         cat_no_exam, X_train, y_train, X_test, y_test))
    res = pd.DataFrame(rows)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    show = ["model", "cv_roc_auc_mean", "test_roc_auc", "test_pr_auc", "test_accuracy",
            "test_recall_sensitivity", "test_specificity", "tn", "fp", "fn", "tp"]
    print("\nRESULTS (5-fold CV & held-out test set):\n")
    print(res[show].to_string(index=False))
    for r in rows:
        print(f"Best params, {r['model']}: {r['best_params']}")

    # one file per model, so running one model does not erase the other's results
    for name in names:
        part = res[res["model"].str.startswith(name)]
        tag = "svm" if name == "SVM" else "logistic"
        out = os.path.join(ROOT, "results", "modeling", f"{tag}_metrics.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        part.to_csv(out, index=False)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
