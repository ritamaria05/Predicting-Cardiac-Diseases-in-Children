"""
Modeling - Feature Importance:
1. Aggregated impurity (Gini / MDI) importance for Decision Tree and Random Forest
   (summing one-hot dummy levels back to their original parent variable).
2. Out-of-sample Permutation Importance (ROC-AUC drop on UCMF_test.csv, 15 repeats)
   evaluated on raw input columns so multi-category variables are not diluted.
3. No-exam ablation (Random Forest trained without the exam findings sopro, b2, pulsos) to uncover
   secondary clinical predictors masked by murmur dominance.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from prepare_split import (
    ROOT,
    RANDOM_STATE,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    MODEL_NUMERICAL,
    MODEL_CATEGORICAL,
    EXAM_FEATURES,
    build_preprocessor,
    load_splits,
    map_transformed_to_parent,
)

BLUE, ORANGE = "#2b5c8f", "#d95f02"


def aggregated_mdi(pipe):
    """Sum Gini/MDI importances of one-hot dummies back to original input columns."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    feat_names = prep.get_feature_names_out()
    parents = map_transformed_to_parent(feat_names)

    df_imp = pd.DataFrame({"parent": parents, "importance": clf.feature_importances_})
    # Merge 'col (missing flag)' into 'col' so every raw input variable has one total MDI score
    df_imp["variable"] = df_imp["parent"].str.replace(r" \(missing flag\)$", "", regex=True)
    return df_imp.groupby("variable", as_index=False)["importance"].sum()


def raw_permutation_importance(pipe, X_test, y_test, n_repeats=15):
    """Permutation importance on raw input columns (whole-feature shuffling)."""
    perm = permutation_importance(
        pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return pd.DataFrame({
        "variable": X_test.columns,
        "perm_auc_drop_mean": perm.importances_mean,
        "perm_auc_drop_std": perm.importances_std,
    })


def run_no_auscultation_ablation(X_train, y_train, X_test, y_test, best_rf_params):
    """Train a Random Forest without the exam findings (sopro, b2, pulsos) to measure secondary signal."""
    cat_sub = [c for c in MODEL_CATEGORICAL if c not in EXAM_FEATURES]
    num_sub = list(MODEL_NUMERICAL)

    clean_params = {k.replace("clf__", ""): v for k, v in best_rf_params.items()}
    rf_ablation = Pipeline([
        ("prep", build_preprocessor(num_cols=num_sub, cat_cols=cat_sub)),
        ("clf", RandomForestClassifier(**clean_params, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_ablation.fit(X_train[num_sub + cat_sub], y_train)

    y_prob = rf_ablation.predict_proba(X_test[num_sub + cat_sub])[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    perm = raw_permutation_importance(rf_ablation, X_test[num_sub + cat_sub], y_test, n_repeats=15)
    perm = perm.sort_values("perm_auc_drop_mean", ascending=False).reset_index(drop=True)
    return auc, pr_auc, perm


def plot_importances(imp_df, abl_perm, abl_auc, out_path):
    """3-panel summary figure:
    (A) Aggregated Gini (MDI) importance: DT vs RF
    (B) Test-set Permutation Importance (ROC-AUC drop): RF
    (C) No-exam RF Permutation Importance (without exam findings: sopro, b2, pulsos)
    """
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2))

    # Panel A: Aggregated Gini MDI (Top 12 by RF)
    top_mdi = imp_df.sort_values("rf_mdi", ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top_mdi))
    h = 0.38
    axes[0].barh(y + h / 2, top_mdi["rf_mdi"], height=h, color=ORANGE, label="Random Forest")
    axes[0].barh(y - h / 2, top_mdi["dt_mdi"], height=h, color=BLUE, label="Decision Tree")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(top_mdi["variable"], fontsize=9.5)
    axes[0].set_xlabel("Aggregated Impurity Importance (MDI)")
    axes[0].set_title("A. Gini Importance (DT vs. RF)", fontsize=11, fontweight="bold", loc="left")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Test Permutation Importance (Top 12 by RF)
    top_perm = imp_df.sort_values("rf_perm_auc_drop", ascending=False).head(12).iloc[::-1]
    axes[1].barh(
        top_perm["variable"],
        top_perm["rf_perm_auc_drop"],
        xerr=top_perm["rf_perm_auc_std"],
        color=ORANGE,
        ecolor="#444444",
        capsize=2.5,
    )
    axes[1].axvline(0, color="#666666", lw=1)
    axes[1].set_xlabel("Test ROC-AUC Drop When Permuted")
    axes[1].set_title("B. Permutation Importance (Full RF)", fontsize=11, fontweight="bold", loc="left")

    # Panel C: No-exam Ablation Permutation Importance (Top 12)
    top_abl = abl_perm.head(12).iloc[::-1]
    axes[2].barh(
        top_abl["variable"],
        top_abl["perm_auc_drop_mean"],
        xerr=top_abl["perm_auc_drop_std"],
        color="#3b7a57",
        ecolor="#444444",
        capsize=2.5,
    )
    axes[2].axvline(0, color="#666666", lw=1)
    axes[2].set_xlabel("Test ROC-AUC Drop When Permuted")
    axes[2].set_title(
        f"C. Ablation RF (No exam findings | AUC={abl_auc:.3f})",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
def main():
    X_train, y_train, X_test, y_test = load_splits()
    dt_pipe = joblib.load(os.path.join(ROOT, "results", "modeling", "models", "decision_tree.joblib"))
    rf_pipe = joblib.load(os.path.join(ROOT, "results", "modeling", "models", "random_forest.joblib"))

    dt_mdi = aggregated_mdi(dt_pipe).rename(columns={"importance": "dt_mdi"})
    rf_mdi = aggregated_mdi(rf_pipe).rename(columns={"importance": "rf_mdi"})
    model_cols = MODEL_NUMERICAL + MODEL_CATEGORICAL
    dt_perm = raw_permutation_importance(dt_pipe, X_test[model_cols], y_test).rename(
        columns={"perm_auc_drop_mean": "dt_perm_auc_drop", "perm_auc_drop_std": "dt_perm_auc_std"}
    )
    rf_perm = raw_permutation_importance(rf_pipe, X_test[model_cols], y_test).rename(
        columns={"perm_auc_drop_mean": "rf_perm_auc_drop", "perm_auc_drop_std": "rf_perm_auc_std"}
    )

    imp = (
        rf_mdi.merge(dt_mdi, on="variable")
        .merge(rf_perm, on="variable")
        .merge(dt_perm, on="variable")
        .sort_values("rf_perm_auc_drop", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["rf_mdi", "dt_mdi", "rf_perm_auc_drop", "rf_perm_auc_std", "dt_perm_auc_drop", "dt_perm_auc_std"]:
        imp[col] = imp[col].round(4)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 15)
    print("FEATURE IMPORTANCE COMPARISON (Aggregated Gini MDI & Test Permutation AUC Drop):\n")
    print(imp.head(15).to_string(index=False))

    # Ablation without exam findings
    rf_params = {f"clf__{k}": v for k, v in rf_pipe.named_steps["clf"].get_params().items()
                 if k in {"n_estimators", "min_samples_leaf", "max_features", "max_depth", "class_weight"}}
    abl_auc, abl_pr, abl_perm = run_no_auscultation_ablation(X_train, y_train, X_test, y_test, rf_params)
    print(f"\nNO-EXAM ABLATION (Random Forest without exam findings: sopro, b2, pulsos):")
    print(f"  Test ROC-AUC = {abl_auc:.4f} | Test PR-AUC = {abl_pr:.4f}")
    print(abl_perm.head(10).round(4).to_string(index=False))
    abl_out = abl_perm.assign(test_roc_auc=round(abl_auc, 4), test_pr_auc=round(abl_pr, 4))
    abl_out.to_csv(os.path.join(ROOT, "results", "modeling", "feature_importance_without_exam.csv"),
                   index=False)

    out_csv = os.path.join(ROOT, "results", "modeling", "feature_importance.csv")
    imp.to_csv(out_csv, index=False)

    out_png = os.path.join(ROOT, "figures", "modeling", "feature_importance.png")
    plot_importances(imp, abl_perm, abl_auc, out_png)
    print(f"\nSaved:\n  {out_csv}\n  {out_png}")


if __name__ == "__main__":
    main()