"""
Bivariate analysis: association between pairs of categorical variables
(chi-square test and bias-corrected Cramér's V), with a heatmap.
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

from categorical_vs_target import ROOT, load_data, cramers_v, holm, strength

VARIABLES = ["normal_x_anormal", "sexo", "age_group", "growth_ref",
             "pulsos", "b2", "sopro_grouped",
             "hda_1", "hda_2", "sintomas",
             "motivo_1", "motivo2_grupo", "convenio_grupo",
             "ppa", "bp_cat", "bmi_cat", "whz_cat"]

STRUCTURAL = {frozenset(p) for p in [
    ("hda_1", "sintomas"), ("hda_2", "sintomas"), ("hda_1", "hda_2"),
    ("ppa", "bp_cat"), ("age_group", "growth_ref"),
    ("age_group", "ppa"), ("age_group", "bp_cat"), ("sexo", "ppa"), ("sexo", "bp_cat"),
]}

BLUE_CMAP = sns.light_palette("#2b5c8f", as_cmap=True)


def pair_test(df, a, b):
    d = df[[a, b]].dropna()
    table = pd.crosstab(d[a], d[b])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p, dof, expected = chi2_contingency(table, correction=False)
    n = int(table.values.sum())
    v, v_corr = cramers_v(chi2, n, table)
    pct_lt5 = (expected < 5).mean() * 100
    return {"var1": a, "var2": b, "n": n, "levels1": table.shape[0], "levels2": table.shape[1],
            "p_value": p, "cramers_v": round(v, 3), "cramers_v_corrected": round(v_corr, 3),
            "strength": strength(v_corr), "cells_expected_lt5_%": round(pct_lt5, 1),
            "assumptions_ok": bool(pct_lt5 <= 20 and expected.min() >= 1),
            "structural": frozenset((a, b)) in STRUCTURAL}


def main():
    df = load_data()
    cols = [c for c in VARIABLES if c in df.columns]
    skipped = [c for c in VARIABLES if c not in df.columns]
    if skipped:
        print(f"[WARNING] columns not found: {skipped}")

    rows = [r for a, b in combinations(cols, 2) if (r := pair_test(df, a, b)) is not None]
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p_value"])
    res = res.sort_values("cramers_v_corrected", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    show = ["var1", "var2", "n", "cramers_v_corrected", "strength", "p_holm",
            "assumptions_ok", "structural"]
    print(f"{len(res)} pairs tested ({len(cols)} variables); missing values dropped pair by pair\n")
    print("STRONGEST ASSOCIATIONS NOT EXPLAINED BY CONSTRUCTION (top 15):")
    print(res.loc[~res["structural"], show].head(15).to_string(index=False))
    print("\nPAIRS ASSOCIATED BY CONSTRUCTION (not interpreted):")
    print(res.loc[res["structural"], show].to_string(index=False))
    bad = res.loc[~res["assumptions_ok"]]
    print(f"\nPairs where the chi-square assumptions are not met: {len(bad)} of {len(res)}"
          f" (max V among them: {bad['cramers_v_corrected'].max() if len(bad) else 0:.2f})")

    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    out_csv = os.path.join(ROOT, "results", "bivariate_categorical", "categorical_vs_categorical.csv")
    res.to_csv(out_csv, index=False)

    # ---- heatmap (lower triangle) ----
    mat = pd.DataFrame(np.nan, index=cols, columns=cols)
    labels = pd.DataFrame("", index=cols, columns=cols)
    for _, r in res.iterrows():
        a, b = r["var1"], r["var2"]
        i, j = (a, b) if cols.index(a) > cols.index(b) else (b, a)   # row below column
        mat.loc[i, j] = r["cramers_v_corrected"]
        labels.loc[i, j] = f"{r['cramers_v_corrected']:.2f}" + ("*" if r["structural"] else "")

    mat, labels = mat.iloc[1:, :-1], labels.iloc[1:, :-1]
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(13, 10.5))
    sns.heatmap(mat, mask=mask, cmap=BLUE_CMAP, vmin=0, vmax=1, annot=labels.values, fmt="",
                annot_kws={"fontsize": 8}, linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Cramér's V (bias-corrected)", "shrink": 0.7}, ax=ax)
    ax.set_title("Association between categorical variables (Cramér's V)\n"
                 "* associated by construction (derived variables), not interpreted",
                 fontsize=12.5, fontweight="bold", loc="left")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    out_png = os.path.join(ROOT, "figures", "bivariate_categorical", "categorical_cramers_v_heatmap.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_csv}\n       {out_png}")


if __name__ == "__main__":
    main()
