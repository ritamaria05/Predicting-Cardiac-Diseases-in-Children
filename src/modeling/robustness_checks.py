"""
Robustness checks of the predictive models (run after train_test_rf.py and svm_logistic.py):

1. Uncertainty: bootstrap 95% confidence intervals of the test ROC-AUC of each model,
   and of the difference between each model and the random forest (paired bootstrap).
2. Decision threshold: threshold that reaches 90% / 95% sensitivity, chosen on
   out-of-fold predictions of the TRAINING set (5-fold CV), then applied once to the test set.
3. Repeated patients: the original ID is unique per record, so a child with several visits
   cannot be identified directly. Birth date + sex is used as a proxy for the patient, and the
   models are re-evaluated on the test records whose proxy never appears in the training set.

Run from the project root:
    python src/modeling/robustness_checks.py
Output: printed tables + results/modeling/robustness_checks.txt
"""
import ast
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(__file__))
from prepare_split import (ROOT, RANDOM_STATE, TEST_SIZE, TARGET, DATA_PATH, DROP_REDUNDANT,
                           MODEL_NUMERICAL, MODEL_CATEGORICAL, load_splits)
from svm_logistic import build_svm_preprocessor

N_BOOT = 2000
MODELS_DIR = os.path.join(ROOT, "results", "modeling", "models")
OUT_TXT = os.path.join(ROOT, "results", "modeling", "robustness_checks.txt")
lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def best_params(csv_name, model_name):
    df = pd.read_csv(os.path.join(ROOT, "results", "modeling", csv_name))
    return ast.literal_eval(df.loc[df["model"] == model_name, "best_params"].iloc[0])


def fitted_linear(estimator, csv_name, model_name, X_train, y_train):
    cols = MODEL_NUMERICAL + MODEL_CATEGORICAL
    pipe = Pipeline([("prep", build_svm_preprocessor(MODEL_NUMERICAL, MODEL_CATEGORICAL)),
                     ("clf", estimator)])
    pipe.set_params(**best_params(csv_name, model_name))
    return pipe.fit(X_train[cols], y_train), cols


def scores(pipe, X):
    clf = pipe.named_steps["clf"]
    return pipe.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") and not isinstance(clf, SVC) \
        else pipe.decision_function(X)


def main():
    X_train, y_train, X_test, y_test = load_splits()
    y = y_test.to_numpy()

    # ---------------------------------------------------------------- models
    dt = joblib.load(os.path.join(MODELS_DIR, "decision_tree.joblib"))
    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))
    svm, cols = fitted_linear(SVC(), "svm_metrics.csv", "SVM", X_train, y_train)
    lr, _ = fitted_linear(LogisticRegression(max_iter=5000), "logistic_metrics.csv",
                          "Logistic regression", X_train, y_train)
    test_scores = {
        "Decision tree": dt.predict_proba(X_test)[:, 1],
        "Random forest": rf.predict_proba(X_test)[:, 1],
        "SVM": scores(svm, X_test[cols]),
        "Logistic regression": scores(lr, X_test[cols]),
    }

    # ------------------------------------------------- 1. bootstrap intervals
    say("1. TEST ROC-AUC WITH 95% BOOTSTRAP CONFIDENCE INTERVALS "
        f"({N_BOOT} resamples of the test set)")
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    boot = {m: [] for m in test_scores}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for m, s in test_scores.items():
            boot[m].append(roc_auc_score(y[idx], s[idx]))
    boot = {m: np.array(v) for m, v in boot.items()}
    ref = "Random forest"
    say(f"{'model':22s} {'AUC':>6s}   95% CI          diff vs RF   95% CI of diff")
    for m, s in test_scores.items():
        auc = roc_auc_score(y, s)
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        if m == ref:
            say(f"{m:22s} {auc:6.3f}   [{lo:.3f}, {hi:.3f}]   (reference)")
        else:
            d = boot[m] - boot[ref]
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            note = "includes 0 -> no significant difference" if dlo <= 0 <= dhi else "excludes 0"
            say(f"{m:22s} {auc:6.3f}   [{lo:.3f}, {hi:.3f}]   {auc - roc_auc_score(y, test_scores[ref]):+.3f}"
                f"       [{dlo:+.3f}, {dhi:+.3f}]  {note}")

    # ----------------------------------------------- 2. decision threshold
    say("\n2. DECISION THRESHOLD FOR A TARGET SENSITIVITY "
        "(chosen on out-of-fold training predictions, evaluated once on the test set)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, pipe, X_tr, X_te, method in [
        ("Random forest", rf, X_train, X_test, "predict_proba"),
        ("Logistic regression", lr, X_train[cols], X_test[cols], "predict_proba"),
    ]:
        oof = cross_val_predict(clone(pipe), X_tr, y_train, cv=cv, method=method, n_jobs=-1)[:, 1]
        te = pipe.predict_proba(X_te)[:, 1]
        default = (te >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, default).ravel()
        say(f"{name}: default threshold 0.5 -> sensitivity {tp/(tp+fn):.1%}, specificity {tn/(tn+fp):.1%}")
        pos = np.sort(oof[y_train.to_numpy() == 1])
        for target in (0.90, 0.95):
            thr = pos[int(np.floor((1 - target) * len(pos)))]     # keeps >= target of positives above it
            pred = (te >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            say(f"   target {target:.0%}: threshold {thr:.3f} -> test sensitivity {tp/(tp+fn):.1%}, "
                f"specificity {tn/(tn+fp):.1%} ({fp} false positives, {fn} false negatives)")

    # --------------------------------------------- 3. repeated patients
    say("\n3. REPEATED PATIENTS (proxy: birth date + sex)")
    analysis = pd.read_csv(DATA_PATH)
    final = pd.read_csv(os.path.join(ROOT, "data", "UCMF_final.csv"),
                        usecols=["data_nascimento", "sexo"])
    assert len(final) == len(analysis), "UCMF_final and UCMF_analysis are not aligned"
    df_model = analysis.drop(columns=[c for c in DROP_REDUNDANT if c in analysis.columns])
    tr_df, te_df = train_test_split(df_model, test_size=TEST_SIZE,
                                    stratify=df_model[TARGET], random_state=RANDOM_STATE)
    assert len(te_df) == len(X_test), "the split could not be reproduced"
    key = final["data_nascimento"].astype(str) + "|" + final["sexo"].astype(str)
    known = final["data_nascimento"].notna() & final["sexo"].notna()
    train_keys = set(key[tr_df.index][known[tr_df.index]])
    seen = (known[te_df.index] & key[te_df.index].isin(train_keys)).to_numpy()
    say(f"test records whose birth date + sex also appears in training: {seen.sum()} "
        f"of {len(seen)} ({seen.mean():.1%})")
    say(f"{'model':22s} {'all test':>9s} {'unseen only':>12s}")
    for m, s in test_scores.items():
        say(f"{m:22s} {roc_auc_score(y, s):9.3f} {roc_auc_score(y[~seen], s[~seen]):12.3f}")
    say("(a birth date + sex match can also be two different children; "
        "the 'unseen' subset is therefore a conservative check)")

    os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved: {OUT_TXT}")


if __name__ == "__main__":
    main()
