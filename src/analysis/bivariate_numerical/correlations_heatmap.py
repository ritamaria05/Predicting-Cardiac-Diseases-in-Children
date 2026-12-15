'''Spearman correlation between the numerical variables (pairwise complete cases), lower-triangle heatmap.'''
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA = os.path.join(ROOT, "data", "UCMF_analysis.csv")
COLS = ["idade", "peso", "altura", "imc", "fc", "pa_sistolica", "pa_diastolica",
        "haz", "waz", "bmiz", "whz"]

df = pd.read_csv(DATA)
cols = [c for c in COLS if c in df.columns]
rho = df[cols].corr(method="spearman")          # missing values dropped pair by pair
os.makedirs(os.path.join(ROOT, "results", "bivariate_numerical"), exist_ok=True)
rho.round(3).to_csv(os.path.join(ROOT, "results", "bivariate_numerical", "spearman_matrix.csv"))

mat = rho.iloc[1:, :-1]
mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
sns.set_theme(style="white", context="notebook")
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(mat, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
            annot_kws={"fontsize": 8}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Spearman rho", "shrink": 0.7}, ax=ax)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "bivariate_numerical", "spearman_heatmap.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"Saved: {out}")