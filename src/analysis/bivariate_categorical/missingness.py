"""
Tests whether missingness indicators are associated with the target (normal_x_anormal)
and whether missingness is structurally explained by age_group (e.g., pediatric measurement protocols).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

from categorical_vs_target import ROOT, TARGET, POSITIVE, load_data, cramers_v, holm, strength
from numerical_vs_target import VARIABLES as NUM_VARS

CHECK_COLS = [
    # Clinical & referral categorical features
    "sopro_grouped", "b2", "pulsos", "motivo_1", "motivo2_grupo",
    "hda_1", "convenio_grupo", "sexo",
    # Raw numerical vitals & anthropometrics
    "idade", "peso", "altura", "imc", "fc", "pa_sistolica", "pa_diastolica",
    # Derived growth & BP features
    "haz", "waz", "bmiz", "whz", "ppa", "bp_cat",
]

STRUCTURAL_AGE_MISSING = {"pa_sistolica", "pa_diastolica", "ppa", "bp_cat", "whz", "whz_cat"}
BLUE, ORANGE = "#2b5c8f", "#d95f02"


def test_missing_vs_cat(is_missing, cat_series):
    d = pd.DataFrame({"miss": is_missing, "cat": cat_series}).dropna()
    table = pd.crosstab(d["miss"], d["cat"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p, _, expected = chi2_contingency(table, correction=False)
    n = int(table.values.sum())
    _, v_corr = cramers_v(chi2, n, table)
    pct_lt5 = (expected < 5).mean() * 100
    return {
        "n": n,
        "p": p,
        "v_corr": round(v_corr, 3),
        "strength": strength(v_corr),
        "assumptions_ok": bool(pct_lt5 <= 20 and expected.min() >= 1),
        "table": table,
    }


def main():
    df = load_data()
    cols = [c for c in CHECK_COLS if c in df.columns and df[c].isna().any()]

    rows = []
    for col in cols:
        miss = df[col].isna()
        miss_pct = round(miss.mean() * 100, 2)

        t_res = test_missing_vs_cat(miss, df[TARGET])
        if t_res is None:
            continue

        tbl = t_res["table"]
        rate_present = tbl.loc[False, POSITIVE] / tbl.loc[False].sum() * 100
        rate_missing = tbl.loc[True, POSITIVE] / tbl.loc[True].sum() * 100

        a_res = test_missing_vs_cat(miss, df["age_group"]) if "age_group" in df.columns else None

        rows.append({
            "variable": col,
            "type": "numerical" if col in NUM_VARS else "categorical",
            "missing_n": int(miss.sum()),
            "missing_%": miss_pct,
            "abnormal_rate_present_%": round(rate_present, 1),
            "abnormal_rate_missing_%": round(rate_missing, 1),
            "diff_pp": round(rate_missing - rate_present, 1),
            "p_target": t_res["p"],
            "v_target": t_res["v_corr"],
            "strength_target": t_res["strength"],
            "assumptions_ok": t_res["assumptions_ok"],
            "p_age_group": a_res["p"] if a_res else np.nan,
            "v_age_group": a_res["v_corr"] if a_res else np.nan,
            "strength_age_group": a_res["strength"] if a_res else None,
            "age_protocol_expected": col in STRUCTURAL_AGE_MISSING,
        })

    res = pd.DataFrame(rows)
    res["p_holm_target"] = holm(res["p_target"])
    res["p_holm_age_group"] = holm(res["p_age_group"].fillna(1.0))
    res.loc[res["p_age_group"].isna(), "p_holm_age_group"] = np.nan
    res = res.sort_values("v_target", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 25)
    show = [
        "variable", "missing_%", "abnormal_rate_present_%", "abnormal_rate_missing_%",
        "diff_pp", "v_target", "strength_target", "p_holm_target",
        "v_age_group", "strength_age_group", "age_protocol_expected",
    ]
    print("MISSINGNESS VS TARGET (normal_x_anormal) & AGE GROUP:\n")
    print(res[show].to_string(index=False))

    informative = res.loc[(res["p_holm_target"] < 0.05) & (res["v_target"] >= 0.10)]
    print(f"\nFeatures with non-negligible informative missingness (V >= 0.10, p_holm < 0.05): "
          f"{len(informative)} of {len(res)}")
    if len(informative):
        print(informative[["variable", "missing_%", "diff_pp", "v_target", "v_age_group"]].to_string(index=False))

    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    out_csv = os.path.join(ROOT, "results", "bivariate_categorical", "missingness_analysis.csv")
    res.to_csv(out_csv, index=False)

        # ---- Dumbbell plot: ANORMAL rate when present vs. missing (for features with >= 1% missing) ----
    EXCLUDE_PLOT = {"ppa", "motivo_1"}   # same missing rows as bp_cat / motivo2_grupo
    plot_df = (res.loc[(res["missing_%"] >= 1.0) & ~res["variable"].isin(EXCLUDE_PLOT)]
                  .sort_values("v_target", ascending=True))
    if len(plot_df):
        sns.set_theme(style="whitegrid", context="notebook")
        fig, ax = plt.subplots(figsize=(10, max(4.5, 0.45 * len(plot_df))))
        y = np.arange(len(plot_df))

        ax.hlines(y, plot_df["abnormal_rate_present_%"], plot_df["abnormal_rate_missing_%"],
                  color="#888888", linewidth=1.8, zorder=1)
        ax.scatter(plot_df["abnormal_rate_present_%"], y, color=BLUE, s=65, label="Present", zorder=2)
        ax.scatter(plot_df["abnormal_rate_missing_%"], y, color=ORANGE, s=65, label="Missing", zorder=2)

        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['variable']} ({r['missing_%']:.1f}% missing)"
                            for _, r in plot_df.iterrows()], fontsize=9.5)

        # right side: association of missingness with the target and with age
        for yi, (_, r) in zip(y, plot_df.iterrows()):
            v_age = f"{r['v_age_group']:.2f}" if pd.notna(r["v_age_group"]) else "  -  "
            ax.text(1.01, yi, f"V target {r['v_target']:.2f} | V age {v_age}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color="#4d4d4d")

        ax.set_xlabel("ANORMAL rate (%)")
        ax.legend(frameon=True, loc="lower right")
        fig.tight_layout()

        out_png = os.path.join(ROOT, "figures", "bivariate_categorical", "missingness_vs_target.png")
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved: {out_csv}\n       {out_png}")
    else:
        print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()