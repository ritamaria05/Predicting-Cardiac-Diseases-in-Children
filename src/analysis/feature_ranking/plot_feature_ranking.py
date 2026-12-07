"""
Figures for the feature ranking (mutual information + mRMR).

Run from the project root:
    python src/analysis/plot_feature_ranking.py

Reads the result tables already saved in results/ (it does not recompute
MI or mRMR) and data/UCMF_analysis.csv for the boxplot and the heatmap.
Saves everything in figures/feature_ranking/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats
from sklearn.metrics import mutual_info_score

import sys

# remove_effect lives in the bivariate_numerical folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bivariate_numerical"))

from correlations import remove_effect   # same age adjustment as the correlations

TARGET = "normal_x_anormal"
EXAM_VARS = {"sopro", "b2", "pulsos"}     # physical exam findings (possible leakage)
OUT = Path("figures/feature_ranking")

COLOR_INFO = "#2c7fb8"     # informative / adds new information
COLOR_NOISE = "#bdbdbd"    # not above chance / adds nothing new
COLOR_REDUNDANT = "#e6550d"


# ---------------------------------------------------------------- helpers
def target_entropy(df):
    """Total uncertainty of the target (nats) = maximum possible MI."""
    p = df[TARGET].value_counts(normalize=True).to_numpy()
    return -np.sum(p * np.log(p))


def clipped_barh(ax, labels, values, colors, xmax, fmt, hatches=None):
    """Horizontal bars; a bar longer than xmax is cut and its value written."""
    y = np.arange(len(labels))
    shown = np.clip(values, None, xmax)
    bars = ax.barh(y, shown, color=colors, edgecolor="white")
    if hatches is not None:
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)
    for yi, v in zip(y, values):
        if v > xmax:
            ax.text(xmax * 0.98, yi, f"{fmt(v)} →", va="center", ha="right",
                    color="white", fontsize=9, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()                      # first item at the top
    return y


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}")


# ------------------------------------------- Figure 1: MI ranking vs chance
def plot_mi_ranking(perm, h_target):
    perm = perm.sort_values("mi", ascending=False).reset_index(drop=True)
    pct = 100 * perm["mi"] / h_target
    chance_pct = 100 * perm["mi_chance_95"] / h_target
    colors = [COLOR_INFO if a else COLOR_NOISE for a in perm["above_chance"]]
    hatches = ["///" if v in EXAM_VARS else "" for v in perm["variable"]]

    # cut the axis so that sopro does not squash every other bar
    xmax = pct.iloc[1:].max() * 1.35

    fig, ax = plt.subplots(figsize=(8, 6))
    y = clipped_barh(ax, perm["variable"], pct.to_numpy(), colors, xmax,
                     fmt=lambda v: f"{v:.0f}%", hatches=hatches)
    ax.scatter(np.clip(chance_pct, None, xmax), y, marker="|", s=250,
               color="black", zorder=3)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Mutual information with the diagnosis (% of the target's uncertainty)")
    ax.set_title("Mutual information ranking")
    ax.legend(handles=[
        Patch(color=COLOR_INFO, label="Above chance (p < 0.05)"),
        Patch(color=COLOR_NOISE, label="Not distinguishable from chance"),
        Patch(facecolor="white", edgecolor="grey", hatch="///", label="Physical exam finding"),
        plt.Line2D([], [], color="black", marker="|", linestyle="", markersize=14,
                   label="Chance level (95th percentile)"),
    ], loc="lower right", fontsize=9)
    save(fig, "mi_ranking.png")


# ------------------------------------- Figure 2: mRMR with / without exam
def plot_mrmr(with_exam, without_exam):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [(with_exam, "With physical exam findings"),
              (without_exam, "Without physical exam findings")]

    # same cut-off on both panels so they are comparable
    others = pd.concat([with_exam.iloc[1:], without_exam.iloc[1:]])["mrmr_score"]
    xmax = max(others.max(), without_exam["mrmr_score"].iloc[0]) * 1.4
    xmin = min(others.min(), 0) * 1.15

    for ax, (res, title) in zip(axes, panels):
        res = res.sort_values("rank")
        s = res["mrmr_score"].to_numpy()
        colors = [COLOR_INFO if v > 0.001 else
                  (COLOR_REDUNDANT if v < -0.01 else COLOR_NOISE) for v in s]
        labels = [f"{r}. {v}" for r, v in zip(res["rank"], res["variable"])]
        clipped_barh(ax, labels, s, colors, xmax, fmt=lambda v: f"{v:.2f}")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlim(xmin, xmax)
        ax.set_title(title)
        ax.set_xlabel("mRMR score (relevance − redundancy, symmetric uncertainty)")

    axes[1].legend(handles=[
        Patch(color=COLOR_INFO, label="Adds new information"),
        Patch(color=COLOR_NOISE, label="Adds nothing (≈ 0)"),
        Patch(color=COLOR_REDUNDANT, label="Redundant with variables already chosen"),
    ], loc="lower right", fontsize=9)
    fig.suptitle("mRMR feature selection (order of selection on the left)")
    fig.tight_layout()
    save(fig, "mrmr_scores.png")


# --------------------------------- Figure 3: heart rate vs age (MI + box)
def plot_fc_age(fc_check, df, h_target):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.1]})

    # a) MI of fc, fc without age, and age, with their chance levels
    order = ["fc", "fc_adj_idade", "idade"]
    names = {"fc": "Heart rate (raw)",
             "fc_adj_idade": "Heart rate vs. same-age peers",
             "idade": "Age"}
    c = fc_check.set_index("variable").loc[order]
    pct = 100 * c["mi"] / h_target
    chance = 100 * c["mi_chance_95"] / h_target
    x = np.arange(len(order))
    ax1.bar(x, pct, color=COLOR_INFO)
    ax1.scatter(x, chance, marker="_", s=900, color="black", zorder=3,
                label="Chance level (95th percentile)")
    for xi, v in zip(x, pct):
        ax1.text(xi, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x, [names[v] for v in order], fontsize=9)
    ax1.set_ylabel("MI with the diagnosis (% of uncertainty)")
    ax1.set_title("Does heart rate add information beyond age?")
    ax1.legend(fontsize=9)

    # b) direction of the effect: heart rate vs same-age peers, by diagnosis
    d = df[["fc", "idade", TARGET]].dropna()
    d = d.assign(fc_adj=remove_effect(d, "fc", "idade"))
    groups = sorted(d[TARGET].unique())
    data = [d.loc[d[TARGET] == g, "fc_adj"] for g in groups]
    ax2.boxplot(data, showfliers=False, widths=0.5)
    ax2.set_xticks(range(1, len(groups) + 1), groups)
    ax2.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Heart rate vs. same-age peers (bpm)")

    u, p = stats.mannwhitneyu(*data)
    medians = {g: x.median() for g, x in zip(groups, data)}
    diff = medians.get("ANORMAL", np.nan) - medians.get("NORMAL", np.nan)
    p_txt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax2.set_title(f"Median difference (abnormal − normal): {diff:+.1f} bpm, "
                  f"Mann-Whitney {p_txt}", fontsize=10)
    print(f"medians vs same-age peers: {medians}, difference {diff:+.2f} bpm, {p_txt}")

    fig.tight_layout()
    save(fig, "fc_beyond_age.png")


# ------------------------------- Figure 4: redundancy heatmap (pairwise SU)
def entropy(codes):
    p = np.bincount(codes) / len(codes)
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def su(a, b):
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    ca, cb = pd.factorize(d["a"])[0], pd.factorize(d["b"])[0]
    ha, hb = entropy(ca), entropy(cb)
    return 0.0 if ha + hb == 0 else 2 * mutual_info_score(ca, cb) / (ha + hb)


def plot_redundancy(df, categorical_vars, numeric_bins):
    # same discretization as in mRMR.py
    dd = pd.DataFrame(index=df.index)
    for v in categorical_vars:
        dd[v] = df[v].astype("object").fillna("MISSING")
    for v, q in numeric_bins.items():
        dd[v] = pd.qcut(df[v], q=q, duplicates="drop").astype("object")

    cols = list(categorical_vars) + list(numeric_bins)
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = su(dd[a], dd[b])

    fig, ax = plt.subplots(figsize=(8, 7))
    vals = m.to_numpy().copy()
    np.fill_diagonal(vals, np.nan)
    vmax = np.nanmax(vals)
    im = ax.imshow(vals, cmap="Oranges", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j:
                v = vals[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * vmax else "black")
    fig.colorbar(im, ax=ax, label="Symmetric uncertainty (0 = independent, 1 = identical)")
    ax.set_title("Redundancy between variables")
    fig.tight_layout()
    save(fig, "redundancy_heatmap.png")
    m.round(4).to_csv("results/feature_ranking/redundancy_su.csv")


# ------------------------------------------------------------------- main
def main():
    df = pd.read_csv("data/UCMF_analysis.csv")
    perm = pd.read_csv("results/feature_ranking/mi_ranking_permutation.csv")
    mrmr_with = pd.read_csv("results/feature_ranking/mrmr_su_with_exam.csv")
    mrmr_without = pd.read_csv("results/feature_ranking/mrmr_su_without_exam.csv")
    fc_check = pd.read_csv("results/feature_ranking/mi_fc_age_check.csv")

    h = target_entropy(df)
    print(f"target uncertainty: {h:.3f} nats")

    plot_mi_ranking(perm, h)
    plot_mrmr(mrmr_with, mrmr_without)
    plot_fc_age(fc_check, df, h)
    plot_redundancy(df,
                    ["sopro", "b2", "pulsos", "motivo2_grupo", "motivo_1",
                     "sintomas", "convenio_grupo", "sexo", "age_group"],
                    {"fc": 5})


if __name__ == "__main__":
    main()
