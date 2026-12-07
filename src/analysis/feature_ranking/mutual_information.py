from sklearn.feature_selection import mutual_info_classif
import pandas as pd
import numpy as np
def mi_ranking(df, target, numeric_vars, categorical_vars, n_repeats=5, seed=5):
    y_all = df[target]
    rows = []
    for var in numeric_vars + categorical_vars:
        is_cat = var in categorical_vars
        x = df[var]
        if is_cat:
            # valores em falta = categoria própria, depois um código por categoria
            x = x.astype("object").fillna("MISSING")
            x = pd.Series(pd.factorize(x)[0], index=df.index)

        # linhas com esta variável e o alvo preenchidos
        d = pd.DataFrame({"x": x, "y": y_all}).dropna()
        y = pd.factorize(d["y"])[0]

        # numéricas: repetir e fazer a média (o estimador tem aleatoriedade)
        vals = [mutual_info_classif(d[["x"]], y, discrete_features=[is_cat],
                                    random_state=seed + i)[0]
                for i in range(1 if is_cat else n_repeats)]

        rows.append({"variable": var,
                     "type": "categorical" if is_cat else "numerical",
                     "n": len(d), "mi": np.mean(vals)})

    return (pd.DataFrame(rows)
            .sort_values("mi", ascending=False)
            .reset_index(drop=True))


def main():
    df = pd.read_csv("data/UCMF_analysis.csv")
    numeric_vars = ["idade", "fc", "pa_sistolica", "pa_diastolica", "bmiz", "haz"]
    categorical_vars = ["sexo", "sopro", "b2", "pulsos", "sintomas",
                        "motivo_1", "motivo2_grupo", "convenio_grupo"]

    ranking = mi_ranking(df, "normal_x_anormal", numeric_vars, categorical_vars)
    print(ranking)
    ranking.to_csv("results/feature_ranking/mi_ranking.csv", index=False)


if __name__ == "__main__":
    main()