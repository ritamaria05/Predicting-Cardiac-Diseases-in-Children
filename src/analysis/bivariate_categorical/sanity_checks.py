"""
Sanity checks, including:
1. Age-stratified categorical associations with the target (normal_x_anormal).
2. Age-confounding check for numerical variables across key categorical groups.
3. Cross-task audit of small-sample / assumption-violating / large-N negligible results.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, kruskal

from categorical_vs_target import ROOT, TARGET, POSITIVE, load_data, cramers_v, holm, strength
from numerical_vs_target import age_adjust

STRATIFIED_VARS = [
    "sopro_grouped", "motivo2_grupo", "motivo_1", "b2", "hda_1",
    "pulsos", "convenio_grupo", "ppa", "bp_cat", "bmi_cat", "sexo",
]


def stratum_assoc(df, col, stratum_label):
    d = df[[col, TARGET]].dropna()
    table = pd.crosstab(d[col], d[TARGET])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p, _, expected = chi2_contingency(table, correction=False)
    n = int(table.values.sum())
    _, v_corr = cramers_v(chi2, n, table)
    pct_lt5 = (expected < 5).mean() * 100
    return {
        "variable": col,
        "age_group": stratum_label,
        "n": n,
        "levels_present": table.shape[0],
        "abnormal_rate_%": round((d[TARGET] == POSITIVE).mean() * 100, 1),
        "p_value": p,
        "cramers_v_corrected": round(v_corr, 3),
        "strength": strength(v_corr),
        "assumptions_ok": bool(pct_lt5 <= 20 and expected.min() >= 1),
    }


def kw_eta2(values, groups):
    d = pd.DataFrame({"x": values, "g": groups}).dropna()
    samples = [grp["x"].values for _, grp in d.groupby("g", observed=True) if len(grp) > 0]
    if len(samples) < 2:
        return np.nan, np.nan
    h, p = kruskal(*samples)
    n, k = len(d), len(samples)
    eta2 = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
    return round(eta2, 3), p


def audit_saved_results():
    print("\n" + "=" * 80)
    print("CHECK 3: CROSS-TASK ARTIFACT & ASSUMPTION AUDIT")
    print("=" * 80)

    cat_t = os.path.join(ROOT, "results", "bivariate_categorical", "categorical_vs_target.csv")
    if os.path.exists(cat_t):
        df_ct = pd.read_csv(cat_t)
        sig_negl = df_ct[(df_ct["p_holm"] < 0.05) & (df_ct["cramers_v_corrected"] < 0.10)]
        bad_assump = df_ct[~df_ct["assumptions_ok"]]
        print(f"[categorical_vs_target] Statistically significant (p_holm<0.05) but NEGLIGIBLE (V<0.10): "
              f"{sig_negl['variable'].tolist()}")
        print(f"[categorical_vs_target] Chi-square assumption failures: {bad_assump['variable'].tolist()}")

    cat_c = os.path.join(ROOT, "results", "bivariate_categorical", "categorical_vs_categorical.csv")
    if os.path.exists(cat_c):
        df_cc = pd.read_csv(cat_c)
        small_n = df_cc[(~df_cc["structural"]) & (df_cc["n"] < 200)]
        if len(small_n):
            print("\n[categorical_vs_categorical] Non-structural pairs with tiny overlap (n < 200):")
            print(small_n[["var1", "var2", "n", "cramers_v_corrected", "p_holm", "assumptions_ok"]].to_string(index=False))

    num_t = os.path.join(ROOT, "results", "bivariate_categorical", "numerical_vs_target.csv")
    if os.path.exists(num_t):
        df_nt = pd.read_csv(num_t)
        flipped = df_nt[
            df_nt["strength_age_adj"].notna()
            & (df_nt["strength"] != "negligible")
            & (df_nt["strength_age_adj"] == "negligible")
        ]
        if len(flipped):
            print("\n[numerical_vs_target] Raw effect becomes NEGLIGIBLE after age adjustment (pure age confounding):")
            print(flipped[["variable", "auc", "strength", "auc_age_adj", "strength_age_adj"]].to_string(index=False))


def main():
    df = load_data()
    cols = [c for c in STRATIFIED_VARS if c in df.columns]

    # ---- CHECK 1: Age-stratified categorical associations with target ----
    rows = []
    for col in cols:
        overall = stratum_assoc(df, col, "ALL (pooled)")
        if overall:
            rows.append(overall)
        for ag, sub in df.groupby("age_group", observed=True):
            r = stratum_assoc(sub, col, str(ag))
            if r:
                rows.append(r)

    strat = pd.DataFrame(rows)
    strat["p_holm"] = holm(strat["p_value"])
    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    out_csv = os.path.join(ROOT, "results", "bivariate_categorical", "age_stratified_target.csv")
    strat.to_csv(out_csv, index=False)

    # Compact pivot summary: pooled V vs each age_group V
    piv = strat.pivot(index="variable", columns="age_group", values="cramers_v_corrected")
    ordered_cols = ["ALL (pooled)"] + [c for c in piv.columns if c != "ALL (pooled)"]
    piv = piv[ordered_cols].sort_values("ALL (pooled)", ascending=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("=" * 80)
    print("CHECK 1: AGE-STRATIFIED CRAMER'S V WITH TARGET (normal_x_anormal)")
    print("=" * 80)
    print(piv.to_string())

    bad_strata = strat[(strat["age_group"] != "ALL (pooled)") & (~strat["assumptions_ok"])]
    if len(bad_strata):
        print("\n[NOTE] Strata where chi-square expected-count assumptions were not met:")
        print(bad_strata[["variable", "age_group", "n", "cramers_v_corrected", "p_holm"]].to_string(index=False))

    # ---- CHECK 2: Numerical vs categorical age-confounding check ----
    print("\n" + "=" * 80)
    print("CHECK 2: AGE CONFOUNDING ON NUMERICAL VITALS/GROWTH ACROSS KEY CATEGORIES")
    print("=" * 80)
    num_check = [c for c in ["fc", "pa_sistolica", "pa_diastolica", "peso", "altura", "imc", "bmiz", "haz", "waz"] if c in df.columns]
    cat_check = [c for c in ["sopro_grouped", "motivo2_grupo"] if c in df.columns]
    conf_rows = []
    for cat in cat_check:
        for num in num_check:
            eta_raw, _ = kw_eta2(df[num], df[cat])
            eta_adj, _ = kw_eta2(age_adjust(df, num), df[cat])
            conf_rows.append({
                "category": cat,
                "numerical": num,
                "eta2_raw": eta_raw,
                "eta2_age_adj": eta_adj,
                "drop": round(eta_raw - eta_adj, 3),
            })
    conf_df = pd.DataFrame(conf_rows).sort_values("eta2_raw", ascending=False)
    print(conf_df.head(12).to_string(index=False))

    # ---- CHECK 3: Cross-task audit ----
    audit_saved_results()

    top_vars = piv.index[:7].tolist()
    plot_strat = strat[(strat["variable"].isin(top_vars)) & (strat["age_group"] != "ALL (pooled)")].copy()
    pooled_map = piv["ALL (pooled)"].to_dict()

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.pointplot(
        data=plot_strat, x="age_group", y="cramers_v_corrected", hue="variable",
        markers="o", linestyles="-", ax=ax,
    )
    ax.set_ylabel("Cramér's V (bias-corrected)")
    ax.set_xlabel("Age group")
    ax.set_ylim(-0.02, 1.0)
    ax.set_title("Sanity check: Stability of categorical-target associations across age groups",
                 fontsize=11.5, fontweight="bold", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    labels = [f"{lbl} (pooled V={pooled_map[lbl]:.2f})" for lbl in labels]
    ax.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, title="Predictor")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()

    out_png = os.path.join(ROOT, "figures", "bivariate_categorical", "age_stratified_cramers_v.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_csv}\n       {out_png}")


if __name__ == "__main__":
    main()