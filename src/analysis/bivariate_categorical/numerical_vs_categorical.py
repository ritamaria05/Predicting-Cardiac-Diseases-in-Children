'''
Bivariate analysis: numerical variables vs categorical variables with several categories.
Kruskal-Wallis test + effect size (eta squared, H-based), raw and adjusted for age, with boxplots.
'''
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal

from categorical_vs_target import ROOT, load_data, holm
from numerical_vs_target import VARIABLES, AGE, age_adjust

CATEGORICAL = ["sexo", "age_group", "growth_ref", "pulsos", "b2", "sopro_grouped",
               "hda_1", "hda_2", "sintomas", "motivo_1", "motivo2_grupo", "convenio_grupo",
               "ppa", "bp_cat", "bmi_cat", "whz_cat"]
MIN_GROUP = 30      
N_FIGURE = 6        
AGE_CATEGORIES = {"age_group", "growth_ref"}

STRUCTURAL = {
    ("idade", "age_group"), ("idade", "growth_ref"),
    ("imc", "bmi_cat"), ("bmiz", "bmi_cat"), ("peso", "bmi_cat"), ("altura", "bmi_cat"),
    ("whz", "whz_cat"), ("peso", "whz_cat"), ("altura", "whz_cat"),
    ("haz", "growth_ref"), ("waz", "growth_ref"), ("bmiz", "growth_ref"), ("whz", "growth_ref"),
    ("pa_sistolica", "bp_cat"), ("pa_diastolica", "bp_cat"), ("idade", "bp_cat"),
    ("pa_sistolica", "ppa"), ("pa_diastolica", "ppa"), ("idade", "ppa"),
}


def effect_strength(eta2):
    return ("negligible" if eta2 < 0.01 else "small" if eta2 < 0.06
            else "medium" if eta2 < 0.14 else "large")


def kruskal_test(values, groups):
    d = pd.DataFrame({"x": values, "g": groups}).dropna()
    sizes = d["g"].value_counts()
    d = d[d["g"].isin(sizes[sizes >= MIN_GROUP].index)]
    samples = [s.values for _, s in d.groupby("g")["x"]]
    if len(samples) < 2:
        return None
    H, p = kruskal(*samples)
    n, k = len(d), len(samples)
    eta2 = max(0.0, (H - k + 1) / (n - k))      
    return {"n": n, "groups": k, "dropped_groups": int((sizes < MIN_GROUP).sum()),
            "H": H, "p": p, "eta2": eta2}


def main():
    df = load_data()
    nums = [c for c in VARIABLES if c in df.columns]
    cats = [c for c in CATEGORICAL if c in df.columns]
    adjusted = {c: age_adjust(df, c) for c in nums if c != AGE}

    rows = []
    for num in nums:
        for cat in cats:
            raw = kruskal_test(df[num], df[cat])
            if raw is None:
                continue
            row = {"numerical": num, "categorical": cat, "n": raw["n"], "groups": raw["groups"],
                   "dropped_groups": raw["dropped_groups"], "p_value": raw["p"],
                   "eta2": round(raw["eta2"], 4), "strength": effect_strength(raw["eta2"]),
                   "structural": (num, cat) in STRUCTURAL or cat in AGE_CATEGORIES}
            if num != AGE:
                adj = kruskal_test(adjusted[num], df[cat])
                if adj is not None:
                    row.update({"p_value_age_adj": adj["p"], 
                                "eta2_age_adj": round(adj["eta2"], 4),
                                "strength_age_adj": effect_strength(adj["eta2"])
                                })
            rows.append(row)

    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p_value"])
    ok = res["p_value_age_adj"].notna()
    res.loc[ok, "p_holm_age_adj"] = holm(res.loc[ok, "p_value_age_adj"])
    res = res.sort_values("eta2", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["numerical", "categorical", "n", "groups", "eta2", "strength",
            "eta2_age_adj", "strength_age_adj", "p_holm", "p_holm_age_adj"]
    print(f"{len(res)} pairs tested ({len(nums)} numerical x {len(cats)} categorical); "
          f"categories with fewer than {MIN_GROUP} rows left out\n")
    print("STRONGEST ASSOCIATIONS NOT EXPLAINED BY CONSTRUCTION (top 20):")
    print(res.loc[~res["structural"], show].head(20).to_string(index=False))
    print("\nPAIRS ASSOCIATED BY CONSTRUCTION OR BY AGE (not interpreted):")
    print(res.loc[res["structural"], show].head(12).to_string(index=False))
    print(f"\nPairs not significant after correction (p_holm >= 0.05): {int((res['p_holm'] >= 0.05).sum())} of {len(res)}")

    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "results", "bivariate_categorical", "numerical_vs_categorical.csv"), index=False)

    top = res.loc[~res["structural"]].head(N_FIGURE)
    sns.set_theme(style="whitegrid", context="notebook")
    n_rows = int(np.ceil(len(top) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(17, 5.2 * n_rows), squeeze=False)
    for ax, (_, r) in zip(axes.flat, top.iterrows()):
        d = df[[r["numerical"], r["categorical"]]].dropna()
        sizes = d[r["categorical"]].value_counts()
        d = d[d[r["categorical"]].isin(sizes[sizes >= MIN_GROUP].index)]
        order = d.groupby(r["categorical"])[r["numerical"]].median().sort_values().index
        sns.boxplot(data=d, x=r["categorical"], y=r["numerical"], order=order, color="#5b8db8",
                    width=0.6, fliersize=2, flierprops=dict(alpha=0.35), ax=ax)
        adj = f" (age-adj. {r['eta2_age_adj']:.2f})" if pd.notna(r.get("eta2_age_adj")) else ""
        ax.set_title(f"{VARIABLES[r['numerical']]} by {r['categorical']}\neta^2 = {r['eta2']:.2f}{adj} | {r['strength']}",
                     fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=35, labelsize=8.5)
        plt.setp(ax.get_xticklabels(), ha="right")
    for ax in list(axes.flat)[len(top):]:
        ax.axis("off")
    fig.suptitle("Numerical variables by category: strongest associations (Kruskal-Wallis)",
                 fontsize=13.5, fontweight="bold", y=1.0)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "bivariate_categorical", "numerical_vs_categorical.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: results/bivariate_categorical/numerical_vs_categorical.csv, {out}")


if __name__ == "__main__":
    main()