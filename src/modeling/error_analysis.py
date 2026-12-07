"""
Modeling - Error & Age-Subgroup Stability Analysis:
1. Profile False Negatives (n=164) and False Positives (n=58) on UCMF_test.csv.
2. Evaluate held-out ROC-AUC, sensitivity, specificity, and accuracy across age_group
   strata (<1, 1-<2, 2-<6, 6-<12, 12-<20).
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from prepare_split import ROOT, load_splits

AGE_ORDER = ["<1", "1-<2", "2-<6", "6-<12", "12-<20"]


def main():
    _, _, X_test, y_test = load_splits()
    dt_pipe = joblib.load(os.path.join(ROOT, "results", "modeling", "models", "decision_tree.joblib"))
    rf_pipe = joblib.load(os.path.join(ROOT, "results", "modeling", "models", "random_forest.joblib"))

    rf_prob = rf_pipe.predict_proba(X_test)[:, 1]
    rf_pred = rf_pipe.predict(X_test)
    dt_prob = dt_pipe.predict_proba(X_test)[:, 1]

    df_eval = X_test.copy()
    df_eval["y_true"] = y_test.values
    df_eval["rf_pred"] = rf_pred
    df_eval["rf_prob"] = rf_prob
    df_eval["dt_prob"] = dt_prob
    df_eval["outcome"] = np.select(
        [
            (df_eval["y_true"] == 1) & (df_eval["rf_pred"] == 1),
            (df_eval["y_true"] == 0) & (df_eval["rf_pred"] == 0),
            (df_eval["y_true"] == 1) & (df_eval["rf_pred"] == 0),
            (df_eval["y_true"] == 0) & (df_eval["rf_pred"] == 1),
        ],
        ["TP", "TN", "FN", "FP"],
        default="OTHER",
    )

    print("=" * 80)
    print("1. ERROR PROFILE ON HELD-OUT TEST SET (Random Forest)")
    print("=" * 80)
    print("\nCounts by outcome:")
    print(df_eval["outcome"].value_counts().to_string())

    print("\nOutcome breakdown by murmur (sopro):")
    print(pd.crosstab(df_eval["sopro"].fillna("MISSING"), df_eval["outcome"]).to_string())

    print("\nTop referral reasons (motivo2_grupo) among False Negatives (missed ANORMAL):")
    fn_df = df_eval[df_eval["outcome"] == "FN"]
    print(fn_df["motivo2_grupo"].fillna("MISSING").value_counts().head(6).to_string())

    print("\nTop referral reasons (motivo2_grupo) among False Positives (false alarm NORMAL):")
    fp_df = df_eval[df_eval["outcome"] == "FP"]
    print(fp_df["motivo2_grupo"].fillna("MISSING").value_counts().head(6).to_string())

    print("\n" + "=" * 80)
    print("2. HELD-OUT PERFORMANCE BY AGE GROUP")
    print("=" * 80)
    rows = []
    for ag in AGE_ORDER:
        sub = df_eval[df_eval["age_group"] == ag]
        if len(sub) == 0:
            continue
        yt = sub["y_true"]
        yp = sub["rf_pred"]
        spec = recall_score(1 - yt, 1 - yp)
        rows.append({
            "age_group": ag,
            "n": len(sub),
            "abnormal_rate_%": round(yt.mean() * 100, 1),
            "dt_roc_auc": round(roc_auc_score(yt, sub["dt_prob"]), 4),
            "rf_roc_auc": round(roc_auc_score(yt, sub["rf_prob"]), 4),
            "rf_accuracy": round(accuracy_score(yt, yp), 4),
            "rf_sensitivity": round(recall_score(yt, yp), 4),
            "rf_specificity": round(spec, 4),
        })

    sub_res = pd.DataFrame(rows)
    print(sub_res.to_string(index=False))

    out_csv = os.path.join(ROOT, "results", "modeling", "rf_age_subgroup_metrics.csv")
    sub_res.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()