"""
Modeling:
- Tune and evaluate a Decision Tree baseline and a Random Forest classifier
  on the stratified split (UCMF_train.csv / UCMF_test.csv).
- Save metrics (results/modeling/tree_rf_metrics.csv), fitted pipelines (results/modeling/models/),
  top decision-tree rules plot (figures/modeling/decision_tree_top_rules.png),
  and ROC / Precision-Recall comparison plot (figures/modeling/tree_rf_roc_pr_curves.png).
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from prepare_split import (
    ROOT,
    RANDOM_STATE,
    POSITIVE,
    NEGATIVE,
    MODEL_NUMERICAL, 
    MODEL_CATEGORICAL,
    EXAM_FEATURES,
    build_preprocessor,
    load_splits,
)

BLUE, ORANGE = "#2b5c8f", "#d95f02"


def evaluate_classifier(name, search, X_test, y_test):
    """Compute CV + held-out test metrics and confusion matrix."""
    best_pipe = search.best_estimator_
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    y_pred = best_pipe.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "model": name,
        "cv_roc_auc_mean": round(search.best_score_, 4),
        "cv_roc_auc_std": round(search.cv_results_["std_test_score"][search.best_index_], 4),
        "test_roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "test_pr_auc": round(average_precision_score(y_test, y_prob), 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall_sensitivity": round(recall_score(y_test, y_pred), 4),
        "test_specificity": round(specificity, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "best_params": str(search.best_params_),
    }
    return metrics, y_prob, y_pred


def plot_tree_rules(dt_pipe, out_path, cat_cols=MODEL_CATEGORICAL):
    """Top 3 levels of the Decision Tree, with readable conditions and the report's colours."""
    import re
    import matplotlib.colors as mcolors

    prep = dt_pipe.named_steps["prep"]
    clf = dt_pipe.named_steps["clf"]
    clean_names = [
        n.replace("num__missingindicator_", "miss_").replace("num__", "").replace("cat__", "")
        for n in prep.get_feature_names_out()
    ]
    fig, ax = plt.subplots(figsize=(22, 10))
    nodes = plot_tree(clf, max_depth=3, feature_names=clean_names,
                      class_names=[NEGATIVE, POSITIVE], filled=True, rounded=True,
                      proportion=True, impurity=False, fontsize=11, ax=ax)

    # categorical splits: "sopro_AUSENTE <= 0.5"  ->  "sopro != AUSENTE"
    cat_pattern = re.compile(rf"^({'|'.join(sorted(cat_cols, key=len, reverse=True))})_(.+) <= 0\.5")

    for t in nodes:
        txt = t.get_text()
        box = t.get_bbox_patch()
        if box is None:
            continue
        if txt.strip() == "(...)":                      # truncated branches: light grey
            box.set_facecolor("#f0f0f0")
            box.set_edgecolor("#c8c8c8")
            t.set_color("#909090")
            continue
        lines = txt.split("\n")
        lines[0] = cat_pattern.sub(r"\1 != \2", lines[0])
        t.set_text("\n".join(lines))
        # recolour: blue = NORMAL, orange = ANORMAL, stronger = purer node
        m = re.search(r"value = \[([\d.]+), ([\d.]+)\]", txt)
        if m:
            p_norm, p_abn = float(m.group(1)), float(m.group(2))
            base = np.array(mcolors.to_rgb(BLUE if p_norm >= p_abn else ORANGE))
            strength = (max(p_norm, p_abn) - 0.5) * 2          # 0 = mixed, 1 = pure
            box.set_facecolor(1 - (1 - base) * (0.15 + 0.6 * strength))

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr(y_test, probs_dict, out_path):
    """Side-by-side ROC and Precision-Recall curves on the held-out test set."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = {"Decision Tree": BLUE, "Random Forest": ORANGE}

    # ROC
    ax = axes[0]
    for name, y_prob in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, lw=2.2, color=colors[name], label=f"{name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2, label="Random baseline (0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve (Held-out Test Set)", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True)

    # Precision-Recall
    ax = axes[1]
    prevalence = y_test.mean()
    for name, y_prob in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        ax.plot(rec, prec, lw=2.2, color=colors[name], label=f"{name} (PR-AUC = {ap_val:.3f})")
    ax.axhline(prevalence, ls="--", color="#888888", lw=1.2, label=f"Prevalence ({prevalence:.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Precision-Recall Curve (Held-out Test Set)", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def tune_tree_and_forest(cat_cols, suffix, X_train, y_train, X_test, y_test, cv):
    """Tune and evaluate the Decision Tree and the Random Forest on one variable set.
    suffix is added to the model names, e.g. " (no exam findings)"."""
    # ---- 1. Decision Tree ----
    dt_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols=MODEL_NUMERICAL, cat_cols=cat_cols)),
        ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])
    dt_grid = {
        "clf__max_depth": [4, 6, 8, 12, None],
        "clf__min_samples_leaf": [10, 25, 50, 100],
        "clf__ccp_alpha": [0.0, 0.0005, 0.001, 0.005],
        "clf__class_weight": [None, "balanced"],
    }
    print(f"Tuning Decision Tree{suffix} (5-fold Stratified CV)...")
    dt_search = GridSearchCV(dt_pipe, param_grid=dt_grid, scoring="roc_auc",
                             cv=cv, n_jobs=-1, refit=True)
    dt_search.fit(X_train, y_train)
    dt_metrics, dt_prob, _ = evaluate_classifier(f"Decision Tree{suffix}", dt_search, X_test, y_test)

    # ---- 2. Random Forest ----
    rf_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols=MODEL_NUMERICAL, cat_cols=cat_cols)),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
    ])
    rf_dist = {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [8, 12, 16, 20, None],
        "clf__min_samples_leaf": [2, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.25, 0.4],
        "clf__class_weight": [None, "balanced", "balanced_subsample"],
    }
    print(f"Tuning Random Forest{suffix} (5-fold Stratified CV, 25 candidates)...")
    rf_search = RandomizedSearchCV(rf_pipe, param_distributions=rf_dist, n_iter=25,
                                   scoring="roc_auc", cv=cv, random_state=RANDOM_STATE,
                                   n_jobs=-1, refit=True)
    rf_search.fit(X_train, y_train)
    rf_metrics, rf_prob, _ = evaluate_classifier(f"Random Forest{suffix}", rf_search, X_test, y_test)

    probs = {"Decision Tree": dt_prob, "Random Forest": rf_prob}
    return dt_search, rf_search, [dt_metrics, rf_metrics], probs


def main():
    X_train, y_train, X_test, y_test = load_splits()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cat_no_exam = [c for c in MODEL_CATEGORICAL if c not in EXAM_FEATURES]
    # (suffix for the model names, tag for the file names, categorical variables)
    versions = [
        ("", "", MODEL_CATEGORICAL),
        (" (no exam findings)", "_no_exam", cat_no_exam),
    ]

    model_dir = os.path.join(ROOT, "results", "modeling", "models")
    fig_dir = os.path.join(ROOT, "figures", "modeling")
    os.makedirs(model_dir, exist_ok=True)

    all_rows, saved = [], []
    for suffix, tag, cat_cols in versions:
        dt_search, rf_search, rows, probs = tune_tree_and_forest(
            cat_cols, suffix, X_train, y_train, X_test, y_test, cv)
        all_rows += rows
        print(f"Best Decision Tree{suffix} params : {dt_search.best_params_}")
        print(f"Best Random Forest{suffix} params : {rf_search.best_params_}")

        # the full models keep their old file names (feature_importance.py and
        # error_analysis.py load them); the new ones get the "_no_exam" tag
        dt_path = os.path.join(model_dir, f"decision_tree{tag}.joblib")
        rf_path = os.path.join(model_dir, f"random_forest{tag}.joblib")
        joblib.dump(dt_search.best_estimator_, dt_path)
        joblib.dump(rf_search.best_estimator_, rf_path)

        tree_png = os.path.join(fig_dir, f"decision_tree_top_rules{tag}.png")
        curves_png = os.path.join(fig_dir, f"tree_rf_roc_pr_curves{tag}.png")
        plot_tree_rules(dt_search.best_estimator_, tree_png)
        plot_roc_pr(y_test, probs, curves_png)
        saved += [dt_path, rf_path, tree_png, curves_png]

    # ---- Summary Table ----
    res = pd.DataFrame(all_rows)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    show = [
        "model", "cv_roc_auc_mean", "cv_roc_auc_std", "test_roc_auc", "test_pr_auc",
        "test_accuracy", "test_f1", "test_precision", "test_recall_sensitivity",
        "test_specificity", "tn", "fp", "fn", "tp",
    ]
    print("\nMODEL COMPARISON (5-Fold CV & Held-Out Test Set):\n")
    print(res[show].to_string(index=False))

    out_csv = os.path.join(ROOT, "results", "modeling", "tree_rf_metrics.csv")
    res.to_csv(out_csv, index=False)
    print("\nSaved:\n  " + "\n  ".join([out_csv] + saved))

if __name__ == "__main__":
    main()