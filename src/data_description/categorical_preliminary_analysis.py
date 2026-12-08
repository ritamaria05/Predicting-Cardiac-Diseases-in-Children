'''Categorical and Date Variables Preliminary Analysis'''
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings

from load_data import (get_input_path, load_dataset, parse_dates,tag_for, data_label, figure_path, DATE_COLS)
path = "UCMF(5).xls"          # original file, adjust the path if needed
df = pd.read_excel(path)      # no renaming, no conversions
tag = "raw"

cat_cols = ["Convenio", "PULSOS", "PPA", "NORMAL X ANORMAL", "B2", "SOPRO",
            "HDA 1", "HDA2", "SEXO", "MOTIVO1", "MOTIVO2"]
DATE_COLS = ["Atendimento", "DN"]
sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE = "#2b5c8f", "#d95f02"

cat_cols = [c for c in cat_cols if c in df.columns] 

# --- FIGURE 1: Categorical Variables ---
n_cols = 2
n_rows = math.ceil(len(cat_cols) / n_cols)

fig = plt.figure(figsize=(8.5, 12.5))
grid = gridspec.GridSpec(
    n_rows, n_cols, figure=fig,
    left=0.20, right=0.97, top=0.97, bottom=0.03,
    wspace=0.85, hspace=0.75,
)

for i, col in enumerate(cat_cols):
    ax = fig.add_subplot(grid[i])

    s = df[col].fillna("MISSING").astype(str)
    val_counts = s.value_counts().head(15)
    labels = list(val_counts.index)
    colors = [ORANGE if l == "MISSING" else BLUE for l in val_counts.index]

    ax.barh(labels, val_counts.values, color=colors, alpha=0.75, edgecolor="white")
    ax.invert_yaxis()
    ax.bar_label(ax.containers[0], padding=3, fontsize=6.5, color="#4d4d4d")

    valid = df[col].notna().sum()
    miss_pct = df[col].isna().mean() * 100
    ax.set_title(
        f"{col}\n"
        f"n={valid:,} | missing {miss_pct:.1f}% | unique={df[col].nunique()}",
        fontsize=8.5, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Count", fontsize=7.5)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.margins(x=0.15)

for j in range(len(cat_cols), n_rows * n_cols):
    fig.add_subplot(grid[j]).axis("off")

out1 = figure_path("categorical_preliminary_analysis", tag)
plt.savefig(out1, dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.close()


# --- FIGURE 2: Date Variables ---
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, col in zip(axes, DATE_COLS):
    s = parse_dates(df[col]).dropna()
    years = s.dt.year.value_counts().sort_index()
    ax.bar(years.index, years.values, color=BLUE, alpha=0.75, edgecolor="white", width=0.8)
    ax.set_yscale("log")
    ax.axvline(s.median().year, color=ORANGE, linestyle="--", linewidth=1.3,
               label=f"Median: {s.median().date()}")
    ax.set_title(f"{col} (n={len(s):,})", fontsize=9, fontweight="bold", loc="left")
    ax.set_xlabel("Year", fontsize=8)
    ax.set_ylabel("Count (log scale)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper left", frameon=True)

fig.tight_layout()
out2 = figure_path("date_preliminary_analysis", tag)
plt.savefig(out2, dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.close()

print(f"Input: {path}")
print(f"Saved: {out1}")
print(f"Saved: {out2}")