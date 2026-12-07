"""
Bivariate analysis: numerical variables vs the target (NORMAL x ANORMAL).
Mann-Whitney U test + effect sizes (AUC and rank-biserial), raw and adjusted for age, with boxplots.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

from categorical_vs_target import ROOT, DATA, TARGET, POSITIVE, holm

NEGATIVE = "NORMAL"
BLUE, ORANGE = "#2b5c8f", "#d95f02"
AGE = "idade"
AGE_BINS = 20 

VARIABLES = {   # variable: label with unit
    "idade": "idade (years)", "peso": "peso (kg)", "altura": "altura (cm)", "imc": "imc (kg/m²)",
    "fc": "fc (bpm)", "pa_sistolica": "pa_sistolica (mmHg)", "pa_diastolica": "pa_diastolica (mmHg)",
    "haz": "haz (height z-score)", "waz": "waz (weight z-score)",
    "bmiz": "bmiz (BMI z-score)", "whz": "whz (weight-for-length z)",
}


def effect_strength(delta):
    """Thresholds of Romano et al. (2006) for the rank-biserial correlation / Cliff's delta."""
    d = abs(delta)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def compare(values, target):
    """ANORMAL vs NORMAL. AUC = probability that a random ANORMAL child has a higher value than a random NORMAL one."""
    d = pd.DataFrame({"x": values, "t": target}).dropna()
    a, b = d.loc[d["t"] == POSITIVE, "x"], d.loc[d["t"] == NEGATIVE, "x"]
    u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    auc = u / (len(a) * len(b))
    return {"n_abn": len(a), "n_norm": len(b), "p": p, "auc": auc, "delta": 2 * auc - 1}, a, b


def age_adjust(df, col):
    """Value minus the median of children of the same age (age bins), i.e. 'compared with same-age peers'."""
    d = df[[col, AGE]].dropna()
    bins = pd.qcut(d[AGE], q=AGE_BINS, duplicates="drop")
    resid = d[col] - d.groupby(bins, observed=True)[col].transform("median")
    return resid.reindex(df.index)


def q(s):
    return f"{s.median():.2f} [{s.quantile(.25):.2f}, {s.quantile(.75):.2f}]"


def main():
    df = pd.read_csv(DATA)
    cols = [c for c in VARIABLES if c in df.columns]
    skipped = [c for c in VARIABLES if c not in df.columns]
    if skipped:
        print(f"[WARNING] columns not found: {skipped}")

    rows = []
    for col in cols:
        raw, a, b = compare(df[col], df[TARGET])
        row = {"variable": col, "n_normal": raw["n_norm"], "n_abnormal": raw["n_abn"],
               "median_IQR_normal": q(b), "median_IQR_abnormal": q(a),
               "p_value": raw["p"], "auc": round(raw["auc"], 3), "rank_biserial": round(raw["delta"], 3),
               "strength": effect_strength(raw["delta"])}
        if col != AGE:
            adj, _, _ = compare(age_adjust(df, col), df[TARGET])
            row.update({"p_value_age_adj": adj["p"], "auc_age_adj": round(adj["auc"], 3),
                        "rank_biserial_age_adj": round(adj["delta"], 3),
                        "strength_age_adj": effect_strength(adj["delta"])})
        rows.append(row)

    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p_value"])
    res["p_holm_age_adj"] = holm(res["p_value_age_adj"].fillna(1.0))
    res.loc[res["variable"] == AGE, "p_holm_age_adj"] = np.nan
    res = res.reindex(res["rank_biserial"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["variable", "n_normal", "n_abnormal", "median_IQR_normal", "median_IQR_abnormal",
            "auc", "strength", "p_holm", "auc_age_adj", "strength_age_adj", "p_holm_age_adj"]
    print(f"{NEGATIVE} vs {POSITIVE}. AUC > 0.5: {POSITIVE} children tend to have higher values. "
          f"Median [Q1, Q3] per group.\n")
    print(res[show].to_string(index=False))

    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "results", "bivariate_categorical", "numerical_vs_target.csv"), index=False)

    sns.set_theme(style="whitegrid", context="notebook")
    n_rows = int(np.ceil(len(cols) / 4))
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.9 * n_rows), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        d = df[[col, TARGET]].dropna()
        sns.boxplot(data=d, x=TARGET, y=col, order=[NEGATIVE, POSITIVE], palette={NEGATIVE: BLUE, POSITIVE: ORANGE},
                    width=0.55, fliersize=2, flierprops=dict(alpha=0.4), ax=ax, hue=TARGET, legend=False)
        r = res.loc[res["variable"] == col].iloc[0]
        adj = f" (age-adj. {r['auc_age_adj']:.2f})" if pd.notna(r.get("auc_age_adj")) else ""
        ax.set_title(f"{VARIABLES[col]}\nAUC {r['auc']:.2f}{adj} | {r['strength']}",
                     fontsize=10, fontweight="bold", loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    fig.suptitle("Numerical variables by class: AUC > 0.5 means ANORMAL children have higher values",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "bivariate_categorical", "numerical_vs_target.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: results/bivariate_categorical/numerical_vs_target.csv, {out}")


if __name__ == "__main__":
    main()
