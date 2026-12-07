import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

def prepare(df, var, target, is_cat):
    # mesma preparação que no ranking: categoria "MISSING" e códigos
    x = df[var]
    if is_cat:
        x = x.astype("object").fillna("MISSING")
        x = pd.Series(pd.factorize(x)[0], index=df.index)
    d = pd.DataFrame({"x": x, "y": df[target]}).dropna()
    return d[["x"]].to_numpy(), pd.factorize(d["y"])[0]


def mi_permutation_test(df, target, numeric_vars, categorical_vars,
                        n_perm=100, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for var in numeric_vars + categorical_vars:
        is_cat = var in categorical_vars
        X, y = prepare(df, var, target, is_cat)

        # MI real (numéricas: média de várias sementes, como antes)
        real = np.mean([mutual_info_classif(X, y, discrete_features=[is_cat],
                                            random_state=seed + i)[0]
                        for i in range(1 if is_cat else n_repeats)])

        # MI com o alvo baralhado, n_perm vezes
        null = np.array([mutual_info_classif(X, rng.permutation(y),
                                             discrete_features=[is_cat],
                                             random_state=seed + k)[0]
                         for k in range(n_perm)])

        # p-valor: proporção de baralhamentos com MI >= ao real
        p = (np.sum(null >= real) + 1) / (n_perm + 1)

        rows.append({"variable": var,
                     "type": "categorical" if is_cat else "numerical",
                     "n": len(y), "mi": real,
                     "mi_chance_95": np.percentile(null, 95),
                     "p_value": p, "above_chance": p < 0.05})
        print(f"{var}: done")

    return (pd.DataFrame(rows)
            .sort_values("mi", ascending=False)
            .reset_index(drop=True))

def main():
    df = pd.read_csv("data/UCMF_analysis.csv")
    numeric_vars = ["idade", "fc", "pa_sistolica", "pa_diastolica", "bmiz", "haz"]
    categorical_vars = ["sexo", "sopro", "b2", "pulsos", "sintomas",
                        "motivo_1", "motivo2_grupo", "convenio_grupo"]

    perm = mi_permutation_test(df, "normal_x_anormal", numeric_vars, categorical_vars)
    print(perm)
    perm.to_csv("results/feature_ranking/mi_ranking_permutation.csv", index=False)


if __name__ == "__main__":
    main()