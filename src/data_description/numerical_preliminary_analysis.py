'''Numerical Variables Preliminary Analysis'''
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from load_data import get_input_path, load_dataset, tag_for, data_label, figure_path

path = get_input_path("Preliminary analysis of numerical variables")
df = load_dataset(path)
tag = tag_for(path)
label = data_label(tag)
sns.set_theme(style="whitegrid", context="notebook")
names = {"idade": "IDADE", "peso": "Peso", "altura": "Altura", "imc": "IMC",
         "pa_sistolica": "PA SISTOLICA", "pa_diastolica": "PA DIASTOLICA", "fc": "FC"}
num_cols = ["idade", "peso", "altura", "imc", "pa_sistolica", "pa_diastolica", "fc"]
units = {
    "idade": "years",
    "peso": "kg",
    "altura": "cm",
    "imc": "kg/m^2",
    "pa_sistolica": "mmHg",
    "pa_diastolica": "mmHg",
    "fc": "bpm",
}
STEP5 = {"pa_sistolica", "pa_diastolica", "fc"}

num_cols = [col for col in num_cols if col in df.columns]
df_num = pd.DataFrame(
    {col: pd.to_numeric(df[col], errors="coerce") for col in num_cols}
)

fig = plt.figure(figsize=(8.5, 12.5))
outer_grid = gridspec.GridSpec(4, 2, figure=fig, left=0.08, right=0.98, top=0.97, bottom=0.04, wspace=0.25, hspace=0.45)

for i, col in enumerate(num_cols):
    inner_grid = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_grid[i], height_ratios=[3.0, 1.1], hspace=0.06
    )
    ax_hist = fig.add_subplot(inner_grid[0])
    ax_box = fig.add_subplot(inner_grid[1], sharex=ax_hist)

    s = df_num[col].dropna()
    title_name = names[col] if tag == "raw" else col
    if col in STEP5:
        bins = np.arange(np.floor(s.min() / 5) * 5 - 2.5, s.max() + 5, 5)   # one bar per multiple of 5
        use_kde = False
    else:
        bins, use_kde = 50, True

    sns.histplot(
        s,
        bins=bins,          # <- was 50
        kde=use_kde,        # <- was True
        kde_kws={"cut": 0},
        stat="count",
        color="#2b5c8f",
        alpha=0.55,
        edgecolor="white",
        linewidth=0.5,
        ax=ax_hist,
    )
        
    

    log = (tag == "raw")
    ax_hist.set_yscale("log" if log else "linear")
    if log:
        ax_hist.set_ylim(0.8, len(s) * 2.5)
    ax_hist.set_xlabel("")

    med = s.median()
    ax_hist.axvline(med, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Median: {med:.1f}")
    ax_hist.axvline(s.min(), color="#e7298a", linestyle=":", linewidth=1.2, label=f"Min: {s.min():.1f}")
    ax_hist.axvline(s.max(), color="#7570b3", linestyle=":", linewidth=1.2, label=f"Max: {s.max():.1f}")

    ax_hist.set_title(
        f"{title_name} ({units[col]}) - {label} (n={len(s):,})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax_hist.set_ylabel("Count (log scale)" if log else "Count", fontsize=8.5)
    ax_hist.legend(fontsize=8, loc="upper right", frameon=True)
    plt.setp(ax_hist.get_xticklabels(), visible=False)

    sns.boxplot(
        x=s,
        ax=ax_box,
        color="#5b8db8",
        width=0.55,
        fliersize=3.5,
        flierprops=dict(marker="o", markerfacecolor="#d95f02", markeredgecolor="none", alpha=0.75),
    )
    ax_box.set_xlabel(f"{title_name} ({units[col]})  |  Range: [{s.min():.1f}, {s.max():.1f}]", fontsize=9)
    ax_box.set_yticks([])

ax_empty = fig.add_subplot(outer_grid[7])
ax_empty.axis("off")

suffix = " (W/ Outliers)" if tag == "raw" else ""
out = figure_path("numerical_preliminary_analysis", tag)
plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.close()

print(f"Input: {path}")
print(f"Saved: {out}")