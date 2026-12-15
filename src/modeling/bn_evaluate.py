'''
Bayesian network: probability tables, predictions and comparison with the other models.
1. Reads the network structure from results/modeling/bn_structure_edges.csv.
2. Learns the probability tables on the training set (BDeu prior, ESS=10).
3. Predicts the test set with three versions of the network:
   - constrained network, missing values as their own category ('MISSING')
   - constrained network, missing values left out of the evidence
   - unconstrained network, missing values as 'MISSING'
4. Compares them with the decision tree and random forest
   (results/modeling/all_models_comparison.csv, figures/modeling/all_models_roc_pr_curves.png).
5. Prints some probability tables and answers "what-if" questions for children without a murmur.
'''
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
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

try:
    from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
except ImportError:
    from pgmpy.models import BayesianNetwork

from prepare_split import ROOT, TARGET, POSITIVE, NEGATIVE, load_splits
from bn_prepare import BN_NODES, load_bn_splits

BLUE, ORANGE, GREEN = "#2b5c8f", "#d95f02", "#2e7d32"


def build_and_fit_bn(edges_df, dag_type, train_df, ess=10):
    '''Instantiate DAG from saved edges and fit CPTs with BDeu Bayesian smoothing.'''
    sub = edges_df[edges_df["dag_type"] == dag_type]
    model = BayesianNetwork(list(zip(sub["source"], sub["target"])))
    model.add_nodes_from(BN_NODES)

    state_names = {col: sorted(train_df[col].dropna().unique().tolist()) for col in BN_NODES}
    estimator = BayesianEstimator(model, train_df, state_names=state_names)
    cpds = estimator.get_parameters(prior_type="BDeu", equivalent_sample_size=ess)
    model.add_cpds(*cpds)
    assert model.check_model(), f"Invalid CPDs learned for {dag_type} BN!"
    return model, state_names   


def predict_proba_exact(model, test_df, state_names):
    '''Fast exact posterior inference P(TARGET = POSITIVE | Markov Blanket evidence)
    by caching unique evidence combinations in test_df.'''
    infer = VariableElimination(model)
    mb_nodes = sorted(model.get_markov_blanket(TARGET))
    target_states = list(model.get_cpds(TARGET).state_names[TARGET])
    pos_idx = target_states.index(POSITIVE)

    # Deduplicate observed Markov Blanket patterns across the 3,218 test rows
    mb_df = test_df[mb_nodes].copy()
    cache = {}
    probs = np.zeros(len(mb_df), dtype=float)

    for row_idx, row in enumerate(mb_df.itertuples(index=False, name=None)):
        if row not in cache:
            evidence = {}
            for col, val in zip(mb_nodes, row):
                if pd.notna(val) and val in state_names[col]:
                    evidence[col] = val
            q = infer.query(variables=[TARGET], evidence=evidence, show_progress=False)
            cache[row] = float(q.values[pos_idx])
        probs[row_idx] = cache[row]

    return probs, len(cache)


def score_predictions(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "model": name,
        "test_roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "test_pr_auc": round(average_precision_score(y_true, y_prob), 4),
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "test_f1": round(f1_score(y_true, y_pred), 4),
        "test_precision": round(precision_score(y_true, y_pred), 4),
        "test_recall_sensitivity": round(recall_score(y_true, y_pred), 4),
        "test_specificity": round(spec, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_all_curves(y_test, probs_dict, out_path):
    '''Combined ROC and Precision-Recall curves comparing DT, RF, and Bayesian Network.'''
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    palette = {
        "Decision Tree": BLUE,
        "Random Forest": ORANGE,
        "Bayesian Network (Constrained)": GREEN,
    }

    # ROC
    ax = axes[0]
    for name, y_prob in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, lw=2.2, color=palette[name], label=f"{name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2, label="Random baseline (0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve Comparison (Held-out Test Set)", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    # PR
    ax = axes[1]
    prev = y_test.mean()
    for name, y_prob in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        ax.plot(rec, prec, lw=2.2, color=palette[name], label=f"{name} (PR-AUC = {ap_val:.3f})")
    ax.axhline(prev, ls="--", color="#888888", lw=1.2, label=f"Prevalence ({prev:.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Precision-Recall Comparison (Held-out Test Set)", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(loc="lower left", frameon=True, fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_clinical_queries(bn_model, state_names):
    '''Print key CPTs and run clinically meaningful posterior queries.'''
    infer = VariableElimination(bn_model)
    target_states = list(bn_model.get_cpds(TARGET).state_names[TARGET])
    pos_idx = target_states.index(POSITIVE)

    print("\n" + "=" * 85)
    print("CLINICAL QUERIES: POSTERIOR P(normal_x_anormal = ANORMAL | Evidence)")
    print("=" * 85)

    scenarios = [
        ("1. Prior (no evidence observed)", {}),
        ("2. Systolic murmur present (sopro=SISTOLICO)", {"sopro": "SISTOLICO"}),
        ("3. Continuous murmur present (sopro=CONTINUO)", {"sopro": "CONTINUO"}),
        ("4. Murmur absent + normal B2 (sopro=AUSENTE, b2=NORMAL)", {"sopro": "AUSENTE", "b2": "NORMAL"}),
        ("5. Murmur absent + abnormal B2 (sopro=AUSENTE, b2=HIPERFONETICA)", {"sopro": "AUSENTE", "b2": "HIPERFONETICA"}),
        ("6. Silent infant <1 referred for symptoms", {"sopro": "AUSENTE", "age_group": "<1", "motivo2_grupo": "sintomas"}),
        ("7. Silent infant <1 pre-surgical screening", {"sopro": "AUSENTE", "age_group": "<1", "motivo2_grupo": "cirurgia"}),
        ("8. Silent child 6-<12 sports clearance", {"sopro": "AUSENTE", "age_group": "6-<12", "motivo2_grupo": "atividade_fisica"}),
        ("9. Silent child 6-<12 symptomatic + high HR", {"sopro": "AUSENTE", "age_group": "6-<12", "motivo2_grupo": "sintomas", "fc_adj_cat": "alta"}),
    ]

    q_rows = []
    for desc, ev in scenarios:
        clean_ev = {k: v for k, v in ev.items() if v in state_names.get(k, [])}
        res = infer.query(variables=[TARGET], evidence=clean_ev, show_progress=False)
        p_abn = float(res.values[pos_idx])
        q_rows.append({"scenario": desc, "P(ANORMAL)_%": round(p_abn * 100, 1)})

    q_df = pd.DataFrame(q_rows)
    print(q_df.to_string(index=False))
    return q_df

DEFAULT_DT_PARAMS = {
    "clf__ccp_alpha": 0.0,
    "clf__class_weight": None,
    "clf__max_depth": 8,
    "clf__min_samples_leaf": 50,
}
DEFAULT_RF_PARAMS = {
    "clf__n_estimators": 300,
    "clf__min_samples_leaf": 20,
    "clf__max_features": 0.4,
    "clf__max_depth": None,
    "clf__class_weight": "balanced",
}


def load_or_refit_tree_rf():
    '''Load saved DT/RF pipelines if present, otherwise refit using the tuned hyperparameters.'''
    dt_path = os.path.join(ROOT, "results", "modeling", "models", "decision_tree.joblib")
    rf_path = os.path.join(ROOT, "results", "modeling", "models", "random_forest.joblib")
    if os.path.exists(dt_path) and os.path.exists(rf_path):
        return joblib.load(dt_path), joblib.load(rf_path)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier
    from prepare_split import RANDOM_STATE, build_preprocessor

    X_train, y_train, _, _ = load_splits()

    dt_pipe = Pipeline([("prep", build_preprocessor()), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))])
    dt_pipe.set_params(**DEFAULT_DT_PARAMS).fit(X_train, y_train)

    rf_pipe = Pipeline([("prep", build_preprocessor()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
    rf_pipe.set_params(**DEFAULT_RF_PARAMS).fit(X_train, y_train)
    return dt_pipe, rf_pipe

def main():
    edges_df = pd.read_csv(os.path.join(ROOT, "results", "modeling", "bn_structure_edges.csv"))
    train_exp, test_exp = load_bn_splits(keep_nan=False)
    train_nan, test_nan = load_bn_splits(keep_nan=True)
    y_test = (test_exp[TARGET] == POSITIVE).astype(int).values

    # 1. constraint network, missing values as their own category ('MISSING')
    con_bn_exp, con_states_exp = build_and_fit_bn(edges_df, "constrained", train_exp, ess=10)
    prob_con_exp, n_uniq_exp = predict_proba_exact(con_bn_exp, test_exp, con_states_exp)

    # 2. constraint network, missing values left out of the evidence (Bayesian marginalization)
    con_bn_nan, con_states_nan = build_and_fit_bn(edges_df, "constrained", train_nan, ess=10)
    prob_con_nan, n_uniq_nan = predict_proba_exact(con_bn_nan, test_nan, con_states_nan)

    # 3. unconstrained network, missing values as 'MISSING'
    unc_bn_exp, unc_states_exp = build_and_fit_bn(edges_df, "unconstrained", train_exp, ess=10)
    prob_unc_exp, _ = predict_proba_exact(unc_bn_exp, test_exp, unc_states_exp)

    print(f"Exact inference completed across {len(y_test)} test patients "
          f"({n_uniq_exp} unique MB states explicit; {n_uniq_nan} unique MB states marginalized).")

    bn_rows = [
        score_predictions("BN Constrained (explicit MISSING)", y_test, prob_con_exp),
        score_predictions("BN Constrained (Bayesian marginalization)", y_test, prob_con_nan),
        score_predictions("BN Unconstrained (explicit MISSING)", y_test, prob_unc_exp),
    ]
    bn_df = pd.DataFrame(bn_rows)

    _, _, X_test_raw, _ = load_splits()
    dt_pipe, rf_pipe = load_or_refit_tree_rf()
    dt_prob = dt_pipe.predict_proba(X_test_raw)[:, 1]
    rf_prob = rf_pipe.predict_proba(X_test_raw)[:, 1]

    tree_rf_sub = pd.DataFrame([
        score_predictions("Decision Tree", y_test, dt_prob),
        score_predictions("Random Forest", y_test, rf_prob),
    ])

    all_df = pd.concat([tree_rf_sub, bn_df], ignore_index=True)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 20)
    print("\n")
    print("Unified Held-Out Test Comparison (Decision Tree vs. Random Forest vs. Bayesian Network)")
    print(all_df.to_string(index=False))

    # Clinical "what-if" inference queries
    q_df = run_clinical_queries(con_bn_exp, con_states_exp)

    # Save outputs
    os.makedirs(os.path.join(ROOT, "results", "modeling"), exist_ok=True)
    out_bn_csv = os.path.join(ROOT, "results", "modeling", "bn_metrics.csv")
    out_all_csv = os.path.join(ROOT, "results", "modeling", "all_models_comparison.csv")
    out_q_csv = os.path.join(ROOT, "results", "modeling", "bn_clinical_queries.csv")
    bn_df.to_csv(out_bn_csv, index=False)
    all_df.to_csv(out_all_csv, index=False)
    q_df.to_csv(out_q_csv, index=False)

    out_png = os.path.join(ROOT, "figures", "modeling", "all_models_roc_pr_curves.png")
    plot_all_curves(
        y_test,
        {
            "Decision Tree": dt_prob,
            "Random Forest": rf_prob,
            "Bayesian Network (Constrained)": prob_con_exp,
        },
        out_png,
    )
    print(f"\nSaved:\n  {out_bn_csv}\n  {out_all_csv}\n  {out_q_csv}\n  {out_png}")


if __name__ == "__main__":
    main()