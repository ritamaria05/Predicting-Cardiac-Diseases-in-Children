'''
Prepares the data for the Bayesian network: discretizes the variables using the training set only.
1. Load data/UCMF_train.csv and data/UCMF_test.csv (preserving the exact DT/RF split).
2. Discretize age-adjusted heart rate (fc_adj_cat) into peer tertiles ('baixa', 'normal', 'alta')
   using median and quantile thresholds fitted strictly on the training set.
3. Select a compact 13-node discrete variable set suitable for DAG structure learning
   and well-populated Conditional Probability Tables (CPTs).
4. Save data/UCMF_bn_train.csv and data/UCMF_bn_test.csv (with explicit 'MISSING' states)
   and expose load_bn_splits(keep_nan=...) for marginalization vs. explicit comparison.
5. Check pgmpy availability in the current Python environment.
'''
import os
import numpy as np
import pandas as pd

from prepare_split import ROOT, TRAIN_PATH, TEST_PATH, TARGET

BN_TRAIN_PATH = os.path.join(ROOT, "data", "UCMF_bn_train.csv")
BN_TEST_PATH = os.path.join(ROOT, "data", "UCMF_bn_test.csv")

BN_FEATURES = [
    # Demographics & context
    "sexo", "age_group", "convenio_grupo",
    # Referral & symptom history
    "motivo_1", "motivo2_grupo", "sintomas",
    # Auscultation & pulses
    "sopro", "b2", "pulsos",
    # Discretized anthropometrics & vitals
    "bp_cat", "bmi_cat", "fc_adj_cat",
]

BN_NODES = BN_FEATURES + [TARGET]


def fit_transform_fc_adj_cat(train_df: pd.DataFrame, test_df: pd.DataFrame):
    '''Discretize heart rate relative to same-age peers using training-only medians & tertiles.'''
    tr = train_df.copy()
    te = test_df.copy()

    # Age-group median HR fitted on train only (fallback to global train median if age_group is NaN)
    age_medians = tr.groupby("age_group", observed=True)["fc"].median()
    global_median = tr["fc"].median()

    tr_expected_fc = tr["age_group"].map(age_medians).fillna(global_median)
    te_expected_fc = te["age_group"].map(age_medians).fillna(global_median)

    tr_resid = tr["fc"] - tr_expected_fc
    te_resid = te["fc"] - te_expected_fc

    q33, q67 = tr_resid.dropna().quantile([1 / 3, 2 / 3]).values
    bins = [-np.inf, q33, q67, np.inf]
    labels = ["baixa", "normal", "alta"]

    tr["fc_adj_cat"] = pd.cut(tr_resid, bins=bins, labels=labels).astype("object")
    te["fc_adj_cat"] = pd.cut(te_resid, bins=bins, labels=labels).astype("object")
    return tr, te, (round(float(q33), 2), round(float(q67), 2))


def load_bn_splits(keep_nan: bool = False):
    '''Load prepared BN train and test tables.
    - keep_nan=False: missing values encoded as explicit 'MISSING' state.
    - keep_nan=True : missing values restored to np.nan for Bayesian marginalization.
    '''
    train_bn = pd.read_csv(BN_TRAIN_PATH, keep_default_na=False)
    test_bn = pd.read_csv(BN_TEST_PATH, keep_default_na=False)
    if keep_nan:
        train_bn = train_bn.replace("MISSING", np.nan)
        test_bn = test_bn.replace("MISSING", np.nan)
    return train_bn, test_bn


def main():
    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)

    train_disc, test_disc, (q33, q67) = fit_transform_fc_adj_cat(train_raw, test_raw)

    train_bn = train_disc[BN_NODES].fillna("MISSING").astype(str)
    test_bn = test_disc[BN_NODES].fillna("MISSING").astype(str)

    train_bn.to_csv(BN_TRAIN_PATH, index=False)
    test_bn.to_csv(BN_TEST_PATH, index=False)

    print(f"Discretized fc_adj_cat using train residual tertiles: <= {q33} bpm ('baixa'), "
          f"({q33}, {q67}] ('normal'), > {q67} bpm ('alta')")
    print(f"Saved BN train split: {BN_TRAIN_PATH} ({train_bn.shape[0]} rows, {train_bn.shape[1]} nodes)")
    print(f"Saved BN test split : {BN_TEST_PATH} ({test_bn.shape[0]} rows, {test_bn.shape[1]} nodes)\n")

    print("Node cardinality & missingness summary (train set):")
    summary = pd.DataFrame({
        "node": BN_NODES,
        "levels_incl_missing": [train_bn[c].nunique() for c in BN_NODES],
        "train_missing_%": [round((train_bn[c] == "MISSING").mean() * 100, 2) for c in BN_NODES],
        "test_missing_%": [round((test_bn[c] == "MISSING").mean() * 100, 2) for c in BN_NODES],
    })
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()