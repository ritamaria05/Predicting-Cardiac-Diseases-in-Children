'''Categorical and Date Variables Preliminary Analysis'''
import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from load_data import get_input_path, parse_dates, tag_for, figure_path

path = get_input_path("Preliminary analysis of categorical variables")
tag = tag_for(path)

if tag == "raw":
    df = pd.read_excel(path)          # original names and labels, nothing changed
    FIGURES = {"categorical_preliminary_analysis":
               ["Convenio", "PULSOS", "PPA", "NORMAL X ANORMAL", "B2", "SOPRO",
                "HDA 1", "HDA2", "SEXO", "MOTIVO1", "MOTIVO2"]}
else:
    df = pd.read_csv(path)
    FIGURES = {
        "categorical_cleaned": ["sexo", "pulsos", "b2", "sopro", "hda_1", "hda_2", "motivo_1"],
        "categorical_new_variables": ["bp_cat", "age_group", "bmi_cat", "whz_cat",
                                      "sintomas", "motivo2_grupo", "convenio_grupo"],
    }

# ordinal variables: plotted in their natural order, not by frequency
ORDER = {
    "bp_cat": ["NORMAL", "PRE-HIPERTENSAO", "HAS-1", "HAS-2"],
    "age_group": ["<1", "1-<2", "2-<6", "6-<12", "12-<20"],
    "bmi_cat": ["baixo_peso", "normal", "excesso_peso", "obesidade"],
    "whz_cat": ["baixo_peso_grave", "baixo_peso", "normal",
                "risco_excesso_peso", "excesso_peso", "obesidade"],
}
# missing = not applicable (bmi_cat only for age >= 2, whz_cat only for WHO-scored children)
NOT_APPLICABLE = {"bmi_cat", "whz_cat"}

sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE = "#2b5c8f", "#d95f02"


def plot_categorical(cols, name):
    cols = [c for c in cols if c in df.columns]
    n_cols = 2
    n_rows = math.ceil(len(cols) / n_cols)
    fig = plt.figure(figsize=(8.5, 2.8 * n_rows))
    grid = gridspec.GridSpec(n_rows, n_cols, figure=fig, left=0.20, right=0.97,
                             top=0.97, bottom=0.03, wspace=0.85, hspace=0.6)

    for i, col in enumerate(cols):
        ax = fig.add_subplot(grid[i])
        if col in NOT_APPLICABLE:
            s = df[col].dropna().astype(str)
        else:
            s = df[col].fillna("MISSING").astype(str)
        val_counts = s.value_counts()
        if col in ORDER:
            order = ORDER[col] + (["MISSING"] if "MISSING" in val_counts.index else [])
            val_counts = val_counts.reindex(order).dropna().astype(int)
        else:
            missing = val_counts.pop("MISSING") if "MISSING" in val_counts.index else None
            val_counts = val_counts.head(15)
            if missing is not None:
                val_counts["MISSING"] = missing

        colors = [ORANGE if l == "MISSING" else BLUE for l in val_counts.index]
        ax.barh(list(val_counts.index), val_counts.values, color=colors, alpha=0.75, edgecolor="white")
        ax.invert_yaxis()
        ax.bar_label(ax.containers[0], padding=3, fontsize=6.5, color="#4d4d4d")

        valid = df[col].notna().sum()
        if col in NOT_APPLICABLE:
            info = f"n={valid:,} | n/a for other ages"
        else:
            info = f"n={valid:,} | missing {df[col].isna().mean() * 100:.1f}%"
        ax.set_title(f"{col}\n{info} | unique={df[col].nunique()}",
                     fontsize=8.5, fontweight="bold", loc="left")
        ax.set_xlabel("Count", fontsize=7.5)
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=7)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.margins(x=0.15)

    for j in range(len(cols), n_rows * n_cols):
        fig.add_subplot(grid[j]).axis("off")

    out = figure_path(name, tag)
    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Saved: {out}")


for name, cols in FIGURES.items():
    plot_categorical(cols, name)
    

# --- FIGURE: Date Variables (raw only; the analysis file has no dates) ---
if tag == "raw":
    DATE_COLS = ["Atendimento", "DN"]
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
    print(f"Saved: {out2}")

print(f"Input: {path}")