"""
Figure: raw heart rate values against the age-specific plausibility limits
used in clean_data.py (BOUNDS_BY_AGE), with clinical/physiological references.

Run from the project root:
    python src/data_description/heart_rate_limits.py
Output: figures/data_description/heart_rate_limits.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw", "UCMF(5).xls")
OUT = os.path.join(ROOT, "figures", "data_description", "heart_rate_limits.png")
BLUE, ORANGE = "#2b5c8f", "#d95f02"

# same age groups and FC limits as mappings.py (lower bound included, upper excluded)
AGE_BINS = [0, 0.25, 1, 3, 7, 12, 18, 20]
FC_LIMITS = [(20, 320), (20, 320), (20, 300), (20, 300), (15, 300), (15, 300), (15, 300)]
UNKNOWN = (15, 320)

df = pd.read_excel(RAW)
fc = pd.to_numeric(df["FC"], errors="coerce")            # range strings (e.g. "120-130") left out
age = pd.to_numeric(df["IDADE"], errors="coerce")
age = age.where(age.between(0, 20, inclusive="left"))    # implausible ages -> unknown

group = pd.cut(age, AGE_BINS, right=False, labels=False)
low = group.map(lambda g: UNKNOWN[0] if pd.isna(g) else FC_LIMITS[int(g)][0])
high = group.map(lambda g: UNKNOWN[1] if pd.isna(g) else FC_LIMITS[int(g)][1])

d = pd.DataFrame({"fc": fc, "low": low, "high": high}).dropna(subset=["fc"])
d = d[d["fc"] > 0]
outside = (d["fc"] < d["low"]) | (d["fc"] > d["high"])
print(f"heart rate values: {len(d)}, outside the age limits: {outside.sum()}")
print("outside values:", sorted(d.loc[outside, "fc"].tolist()))

bins = np.logspace(np.log10(5), np.log10(12000), 70)
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist([d.loc[~outside, "fc"], d.loc[outside, "fc"]], bins=bins, stacked=True,
        color=[BLUE, ORANGE], edgecolor="white", linewidth=0.4,
        label=["Within the limits for the age",
               f"Outside the limits for the age (n={outside.sum()})"])
ax.axvspan(250, 300, color="grey", alpha=0.2, label="Infant SVT, typical range (250-300)")
ax.axvline(190, color="grey", ls="--", lw=1.2, label="PEWS highest alert, under 2 years (>190)")
ax.axvline(20, color="#c0392b", ls="-.", lw=1.2, label="Lower limits (20 under 7 years; 15 from 7 years)")
ax.axvline(15, color="#c0392b", ls="-.", lw=1.2)
ax.axvline(320, color="#c0392b", lw=1.4, label="Upper limit in infants (320)")
ax.axvline(600, color="black", ls=":", lw=1.4, label="Fastest heart rate ever reported (600)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Heart rate (bpm, log scale)")
ax.set_ylabel("Number of records (log scale)")
ax.legend(fontsize=8.5, loc="upper right", frameon=True)
ax.grid(alpha=0.3)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved: {OUT}")
