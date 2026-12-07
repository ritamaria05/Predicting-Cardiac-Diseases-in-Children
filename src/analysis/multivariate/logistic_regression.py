import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

TARGET = "normal_x_anormal"


def prepare(df, numeric_vars, categorical_vars):
    d = df[numeric_vars + categorical_vars + [TARGET]].copy()
    # categorical: missing = its own category (as in the MI)
    for c in categorical_vars:
        d[c] = d[c].astype("object").fillna("MISSING")
    # merge rare categories
    MERGE = {
    "sopro": {"SISTOLICO E DIASTOLICO": "OUTRO SOPRO",
              "DIASTOLICO": "OUTRO SOPRO",
              "CONTINUO": "OUTRO SOPRO"},
    "pulsos": {"FEMORAIS DIMINUIDOS": "DIMINUIDOS"}}
    for c, mapping in MERGE.items():
        if c in d:
            d[c] = d[c].replace(mapping)
    # numerical: complete rows only
    d = d.dropna()
    # standardize numerical variables: odds ratios become "per 1 SD"
    for c in numeric_vars:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    # target as 0/1: 1 = abnormal (the event we're modelling)
    d["y"] = (d[TARGET] == "ANORMAL").astype(int)
    return d


def build_formula(numeric_vars, categorical_vars, ref):
    # e.g. "y ~ idade + fc + C(sopro, Treatment(reference='NAO')) + ..."
    terms = list(numeric_vars)
    for c in categorical_vars:
        terms.append(f"C({c}, Treatment(reference={ref[c]!r}))")
    return "y ~ " + " + ".join(terms)


def explanatory_logit(df, numeric_vars, categorical_vars, label):
    d = prepare(df, numeric_vars, categorical_vars)

    # reference category = the most frequent one in each variable
    ref = {c: d[c].value_counts().idxmax() for c in categorical_vars}

    # 1. the full model, fitted on all the children
    model = smf.logit(build_formula(numeric_vars, categorical_vars, ref),
                      data=d).fit(disp=False)

    # 2. odds ratios with 95% confidence intervals
    ci = model.conf_int()
    table = pd.DataFrame({"odds_ratio": np.exp(model.params),
                          "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
                          "p_value": model.pvalues}).drop(index="Intercept")
    # readable names: "sopro = SIM (vs NAO)" instead of statsmodels' syntax
    table.index = [re.sub(r"C\((\w+), Treatment\(reference='(.*)'\)\)\[T\.(.*)\]",
                          r"\1 = \3 (vs \2)", i) for i in table.index]

    # 3. importance of each variable: how much worse is the model without it?
    rows = []
    for v in numeric_vars + categorical_vars:
        others_num = [x for x in numeric_vars if x != v]
        others_cat = [x for x in categorical_vars if x != v]
        reduced = smf.logit(build_formula(others_num, others_cat, ref),
                            data=d).fit(disp=False)
        lr = 2 * (model.llf - reduced.llf)               # likelihood ratio
        df_diff = model.df_model - reduced.df_model      # parameters removed
        rows.append({"variable": v, "lr_stat": lr, "df": int(df_diff),
                     "p_value": stats.chi2.sf(lr, df_diff)})
    importance = (pd.DataFrame(rows)
                  .sort_values("lr_stat", ascending=False)
                  .reset_index(drop=True))

    print(f"\n=== {label} ===")
    print(f"children used: {len(d)}, McFadden pseudo R2 = {model.prsquared:.3f}")
    print("reference categories:", ref)
    return model, table, importance

df = pd.read_csv("data/UCMF_analysis.csv")
numeric_vars = ["idade", "fc", "bmiz", "haz"]
cats_all = ["sopro", "b2", "pulsos", "motivo2_grupo",
            "sintomas", "convenio_grupo", "sexo"]
cats_no_exam = [c for c in cats_all if c not in ("sopro", "b2", "pulsos")]

for cats, tag in [(cats_all, "with_exam"), (cats_no_exam, "without_exam")]:
    model, table, importance = explanatory_logit(df, numeric_vars, cats, tag)
    print(table.round(3))
    print(importance.round(3))
    table.to_csv(f"results/multivariate/logit_odds_ratios_{tag}.csv")
    importance.to_csv(f"results/multivariate/logit_importance_{tag}.csv", index=False)