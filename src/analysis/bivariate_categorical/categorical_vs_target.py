"""
Bivariate analysis: association of each categorical variable with the target
(normal_x_anormal), using the chi-square test and Cramér's V.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA = os.path.join(ROOT, "data", "UCMF_analysis.csv")
TARGET = "normal_x_anormal"
POSITIVE = "ANORMAL"
MIN_CATEGORY_N = 30      

# note shown in the output: original variable or derived/grouped from another one
NOTES = {
    "sexo": "original", "pulsos": "original", "b2": "original", "sopro": "original",
    "sopro_grouped": "grouped from sopro (in memory only)",
    "hda_1": "original", "motivo_1": "original", "ppa": "derived (blood pressure, age, sex)",
    "hda_2": "original (filled with NENHUM)",
    "motivo_2": "original, many levels", "convenio": "original, many levels",
    "motivo2_grupo": "grouped from motivo_2", "convenio_grupo": "grouped from convenio",
    "sintomas": "derived from hda_1 / hda_2", "bp_cat": "derived (blood pressure, age, sex)",
    "growth_ref": "technical (growth chart used)", "age_group": "derived from idade",
    "bmi_cat": "derived from bmiz / imc", "whz_cat": "derived from whz",
}


def load_data():
    """Load the analysis file and add the grouped version of sopro (in memory only,
    the CSV in data/ is not changed). DIASTOLICO (12 rows) and SISTOLICO E DIASTOLICO (3 rows)
    are too rare for the chi-square test, so they are merged: any murmur with a diastolic component."""
    df = pd.read_csv(DATA)
    if "sopro" in df.columns:
        df["sopro_grouped"] = df["sopro"].replace({
            "DIASTOLICO": "DIASTOLICO OU MISTO",
            "SISTOLICO E DIASTOLICO": "DIASTOLICO OU MISTO",
        })
    return df


def cramers_v(chi2, n, table):
    """Cramér's V and its bias-corrected version (Bergsma 2013)."""
    r, k = table.shape
    phi2 = chi2 / n
    v = np.sqrt(phi2 / min(r - 1, k - 1))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    v_corr = np.sqrt(phi2c / min(kc - 1, rc - 1)) if min(kc, rc) > 1 else 0.0
    return v, v_corr


def holm(p_values):
    """Holm correction for multiple tests (adjusted p-values)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def strength(v):
    return ("negligible" if v < 0.1 else "weak" if v < 0.3
            else "moderate" if v < 0.5 else "strong")


def test_against_target(df, col):
    d = df[[col, TARGET]].dropna()
    table = pd.crosstab(d[col], d[TARGET])
    chi2, p, dof, expected = chi2_contingency(table, correction=False)
    n = int(table.values.sum())
    v, v_corr = cramers_v(chi2, n, table)

    pct_lt5 = (expected < 5).mean() * 100
    ok = (pct_lt5 <= 20) and (expected.min() >= 1)

    rate = (table[POSITIVE] / table.sum(axis=1))
    big = rate[table.sum(axis=1) >= MIN_CATEGORY_N]
    return {
        "variable": col, "note": NOTES.get(col, ""), "n": n, "levels": table.shape[0],
        "missing_%": round(df[col].isna().mean() * 100, 2),
        "chi2": round(chi2, 1), "dof": dof, "p_value": p,
        "cramers_v": round(v, 3), "cramers_v_corrected": round(v_corr, 3),
        "strength": strength(v_corr),
        "min_expected": round(expected.min(), 1), "cells_expected_lt5_%": round(pct_lt5, 1),
        "assumptions_ok": ok,
        "abnormal_rate_overall_%": round((d[TARGET] == POSITIVE).mean() * 100, 1),
        "abnormal_rate_min_%": round(big.min() * 100, 1) if len(big) else None,
        "level_of_min": big.idxmin() if len(big) else None,
        "abnormal_rate_max_%": round(big.max() * 100, 1) if len(big) else None,
        "level_of_max": big.idxmax() if len(big) else None,
    }


def main():
    df = load_data()
    cat_cols = [c for c in NOTES if c in df.columns]
    missing = [c for c in NOTES if c not in df.columns]
    if missing:
        print(f"[WARNING] columns not found: {missing}")

    results = pd.DataFrame([test_against_target(df, c) for c in cat_cols])

    results["p_holm"] = holm(results["p_value"])
    results = results.sort_values("cramers_v_corrected", ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["variable", "note", "n", "levels", "cramers_v_corrected", "strength", "p_holm",
            "assumptions_ok", "min_expected", "cells_expected_lt5_%",
            "abnormal_rate_min_%", "level_of_min", "abnormal_rate_max_%", "level_of_max"]
    print(f"Target: {TARGET} (positive class: {POSITIVE}); rows with missing values are dropped pair by pair\n")
    print(results[show].to_string(index=False))

    bad = results.loc[~results["assumptions_ok"], "variable"].tolist()
    if bad:
        print(f"\n[WARNING] chi-square assumptions not met (too many small expected counts): {bad}")
        print("          use the grouped/derived version of these variables for interpretation.")

    os.makedirs(os.path.join(ROOT, "results", "bivariate_categorical"), exist_ok=True)
    out = os.path.join(ROOT, "results", "bivariate_categorical", "categorical_vs_target.csv")
    results.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
