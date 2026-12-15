'''
Domain-constrained Bayesian network WITHOUT the physical exam findings (sopro, b2, pulsos),
built exactly like the main one (same discretised data, hill climbing + BIC, clinical blacklist,
BDeu CPTs, exact inference), so it can be compared with the other no-exam models.

Run from the project root (after bn_prepare.py):
    python src/modeling/bn_no_exam.py
Output: results/modeling/bn_no_exam_metrics.csv and results/modeling/bn_no_exam_edges.csv
'''
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import bn_structure
import bn_evaluate
from bn_prepare import BN_NODES, load_bn_splits
from prepare_split import ROOT, TARGET, POSITIVE

EXAM = {"sopro", "b2", "pulsos"}
NODES = [n for n in BN_NODES if n not in EXAM]

# the structure and fitting functions read these module-level lists: restrict them to the no-exam nodes
bn_structure.BN_NODES = NODES
bn_structure.CLINICAL = [c for c in bn_structure.CLINICAL if c not in EXAM]
bn_evaluate.BN_NODES = NODES


def main():
    train_bn, test_bn = load_bn_splits(keep_nan=False)
    train_bn, test_bn = train_bn[NODES], test_bn[NODES]

    print("Learning domain-constrained DAG without exam findings (Hill Climbing + BIC)...")
    model, bic, bdeu = bn_structure.learn_dag(train_bn, black_list=bn_structure.build_domain_blacklist(),
                                              max_indegree=4)
    edges = pd.DataFrame([{"dag_type": "constrained_no_exam", "source": u, "target": v}
                          for u, v in sorted(model.edges())])
    print(f"{len(edges)} edges | BIC = {bic}")
    print("Markov blanket of the target:", sorted(model.get_markov_blanket(TARGET)))

    bn, states = bn_evaluate.build_and_fit_bn(edges, "constrained_no_exam", train_bn, ess=10)
    probs, n_patterns = bn_evaluate.predict_proba_exact(bn, test_bn, states)
    y_test = (test_bn[TARGET] == POSITIVE).astype(int).to_numpy()
    res = pd.DataFrame([bn_evaluate.score_predictions("BN Constrained, no exam findings", y_test, probs)])
    print(res.to_string(index=False))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "results", "modeling", "bn_no_exam_metrics.csv"), index=False)
    edges.to_csv(os.path.join(ROOT, "results", "modeling", "bn_no_exam_edges.csv"), index=False)
    print("Saved: results/modeling/bn_no_exam_metrics.csv, results/modeling/bn_no_exam_edges.csv")


if __name__ == "__main__":
    main()
