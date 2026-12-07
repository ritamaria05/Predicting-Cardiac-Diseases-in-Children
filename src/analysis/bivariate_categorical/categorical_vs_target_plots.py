"""
Figures for the association between categorical variables and the target:
100% stacked bars (ANORMAL vs NORMAL) per category, with the overall abnormal rate as a reference line.
"""
import os
import re
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from categorical_vs_target import ROOT, TARGET, POSITIVE, load_data, test_against_target

BLUE, ORANGE = "#2b5c8f", "#d95f02"
MIN_N = 30   

VARIABLES = ["sopro_grouped", "motivo_1", "motivo2_grupo", "b2",
             "age_group", "hda_1", "pulsos", "convenio_grupo"]
ORDERED = {"age_group"}  


def age_key(label):
    return -1 if str(label).startswith("<") else int(re.search(r"\d+", str(label)).group())


def draw(ax, df, col):
    d = df[[col, TARGET]].dropna()
    overall = (d[TARGET] == POSITIVE).mean() * 100
    ct = pd.crosstab(d[col], d[TARGET])
    total = ct.sum(axis=1)
    dropped = int((total < MIN_N).sum())
    ct, total = ct[total >= MIN_N], total[total >= MIN_N]
    share = ct[POSITIVE] / total * 100

    if col in ORDERED:
        order = sorted(share.index, key=age_key)[::-1]      
    else:
        order = share.sort_values().index                     
    share, total = share[order], total[order]
    labels = [str(l)[:32] for l in order]

    ax.barh(labels, share.values, color=ORANGE, alpha=0.85, edgecolor="white", label=POSITIVE)
    ax.barh(labels, 100 - share.values, left=share.values, color=BLUE, alpha=0.7,
            edgecolor="white", label="NORMAL")
    ax.axvline(overall, color="black", linestyle="--", linewidth=1.2)
    for y, (s, n) in enumerate(zip(share.values, total.values)):
        ax.text(s - 1 if s > 12 else s + 1, y, f"{s:.0f}%", ha="right" if s > 12 else "left",
                va="center", fontsize=8.5, color="white" if s > 12 else "black", fontweight="bold")
        ax.text(101, y, f"n={n:,}", va="center", fontsize=8, color="#4d4d4d")

    res = test_against_target(df, col)
    note = f" | {dropped} small categories not shown" if dropped else ""
    ax.set_title(f"{col} — V={res['cramers_v_corrected']:.2f} ({res['strength']}){note}",
                 fontsize=10.5, fontweight="bold", loc="left")
    ax.set_xlim(0, 118)
    ax.set_xlabel(f"% of rows (dashed line: overall {POSITIVE} rate {overall:.1f}%)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8.5)


def main():
    df = load_data()
    cols = [c for c in VARIABLES if c in df.columns]
    skipped = [c for c in VARIABLES if c not in df.columns]
    if skipped:
        print(f"[WARNING] columns not found: {skipped}")

    sns.set_theme(style="whitegrid", context="notebook")
    n_rows = math.ceil(len(cols) / 2)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 3.6 * n_rows), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        draw(ax, df, col)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=True)
    fig.suptitle("Abnormal rate by category: strongest categorical variables vs target",
                 fontsize=13.5, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    os.makedirs(os.path.join(ROOT, "figures", "bivariate_categorical"), exist_ok=True)
    out = os.path.join(ROOT, "figures", "bivariate_categorical", "categorical_vs_target.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()