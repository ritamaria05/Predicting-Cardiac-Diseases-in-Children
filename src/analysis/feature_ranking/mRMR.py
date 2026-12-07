import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

def discretize(df, categorical_vars, numeric_bins):
    # categóricas: valores em falta = "MISSING"
    # numéricas: grupos por quantis (NaN continua NaN)
    out = pd.DataFrame(index=df.index)
    for v in categorical_vars:
        out[v] = df[v].astype("object").fillna("MISSING")
    for v, q in numeric_bins.items():
        out[v] = pd.qcut(df[v], q=q, duplicates="drop").astype("object")
    return out


def entropy(codes):
    # incerteza de uma variável: H = -soma(p * log p)
    p = np.bincount(codes) / len(codes)
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def su(dd, a, b):
    # incerteza simétrica: MI normalizado entre 0 e 1
    d = dd[[a, b]].dropna()
    ca, cb = pd.factorize(d[a])[0], pd.factorize(d[b])[0]
    ha, hb = entropy(ca), entropy(cb)
    if ha + hb == 0:
        return 0.0
    return 2 * mutual_info_score(ca, cb) / (ha + hb)


def mrmr_su(df, target, categorical_vars, numeric_bins):
    variables = list(categorical_vars) + list(numeric_bins)
    dd = discretize(df, list(categorical_vars) + [target], numeric_bins)

    relevance = {v: su(dd, v, target) for v in variables}

    cache = {}
    def pair(a, b):
        key = tuple(sorted((a, b)))
        if key not in cache:
            cache[key] = su(dd, a, b)
        return cache[key]

    selected, rows, remaining = [], [], list(variables)
    while remaining:
        scores = {}
        for v in remaining:
            red = np.mean([pair(v, s) for s in selected]) if selected else 0.0
            scores[v] = (relevance[v] - red, red)
        best = max(scores, key=lambda v: scores[v][0])
        selected.append(best)
        remaining.remove(best)
        rows.append({"rank": len(selected), "variable": best,
                     "relevance_su": relevance[best],
                     "redundancy_su": scores[best][1],
                     "mrmr_score": scores[best][0]})
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv("data/UCMF_analysis.csv")
    cats_all = ["sopro", "b2", "pulsos", "motivo2_grupo", "motivo_1",
                "sintomas", "convenio_grupo", "sexo", "age_group"]
    exam = ["sopro", "b2", "pulsos"]
    cats_no_exam = [v for v in cats_all if v not in exam]

    res_all = mrmr_su(df, "normal_x_anormal", cats_all, {"fc": 5})
    res_no_exam = mrmr_su(df, "normal_x_anormal", cats_no_exam, {"fc": 5})

    res_all.to_csv("results/feature_ranking/mrmr_su_with_exam.csv", index=False)
    res_no_exam.to_csv("results/feature_ranking/mrmr_su_without_exam.csv", index=False)


if __name__ == "__main__":
    main()