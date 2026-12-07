from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

TARGET = "normal_x_anormal"
FIG_DIR = Path("figures/multivariate/pca")
RES_DIR = Path("results/multivariate")


def run_pca(df, features, label):
    """Standardize, run PCA with all components, print and return the results."""
    print(f"\n=== {label} ===")
    d = df[features + [TARGET]].dropna()      # X and Y lose the same rows
    X = d[features]
    Y = d[TARGET]
    print(f"children used: {len(d)} of {len(df)} "
          f"(median age {d['idade'].median():.1f} years)")

    # standardization: mean 0, standard deviation 1 for every variable
    X_scaled = StandardScaler().fit_transform(X)

    # PCA with all components
    pca = PCA()
    scores = pca.fit_transform(X_scaled)

    # how much variance each PC explains
    pcs = [f"PC{i+1}" for i in range(len(features))]
    explained = pd.Series(pca.explained_variance_ratio_, index=pcs)
    print(explained.round(3))
    print("cumulative:", explained.cumsum().round(3).to_list())

    # what each component is made of
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=pcs)
    print(loadings.round(2))

    return {"label": label, "features": features, "n": len(d),
            "explained": explained, "loadings": loadings,
            "scores": pd.DataFrame(scores, index=d.index, columns=pcs), "y": Y}


# ------------------------------------------------------------------ plots
def plot_scree(res, fname):
    """Variance explained per component + cumulative, with the Kaiser line."""
    exp = res["explained"]
    x = np.arange(1, len(exp) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x, 100 * exp, color="#2c7fb8", label="Explained by each component")
    ax.plot(x, 100 * exp.cumsum(), marker="o", color="black", label="Cumulative")
    ax.axhline(100 / len(exp), color="grey", linestyle="--",
               label=f"Kaiser threshold (1/{len(exp)} = {100 / len(exp):.0f}%)")
    for xi, v in zip(x, exp):
        ax.text(xi, 100 * v / 2, f"{100 * v:.0f}%", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(x, exp.index)
    ax.set_ylabel("% of total variance")
    ax.set_ylim(0, 105)
    ax.set_title(f"PCA: variance explained\n{res['label']}, n = {res['n']}")
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout()
    save(fig, fname)


def plot_loadings(res, fname):
    """Heatmap of the loadings: which variables make up each component."""
    L = res["loadings"]
    fig, ax = plt.subplots(figsize=(1.1 * L.shape[1] + 3, 0.6 * L.shape[0] + 2))
    im = ax.imshow(L.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(L.shape[1]),
                  [f"{pc}\n({100 * v:.0f}%)" for pc, v in res["explained"].items()])
    ax.set_yticks(range(L.shape[0]), L.index)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            v = L.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Loading")
    ax.set_title(f"PCA loadings\n{res['label']}")
    fig.tight_layout()
    save(fig, fname)


def plot_scores(res, fname, pcs=("PC1", "PC2")):
    """PC1 vs PC2 for every child, colored by diagnosis, with the variable arrows."""
    s, y, L = res["scores"], res["y"], res["loadings"]
    a, b = pcs
    colors = {"NORMAL": "#2c7fb8", "ANORMAL": "#e6550d"}

    fig, ax = plt.subplots(figsize=(8, 7))
    for g in ["NORMAL", "ANORMAL"]:
        m = y == g
        ax.scatter(s.loc[m, a], s.loc[m, b], s=6, alpha=0.15,
                   color=colors[g], edgecolors="none", label=f"{g} (n = {m.sum()})")
    # group centres, to see whether the groups separate at all
    for g in ["NORMAL", "ANORMAL"]:
        m = y == g
        ax.scatter(s.loc[m, a].mean(), s.loc[m, b].mean(), s=180, marker="X",
                   color=colors[g], edgecolors="black", linewidths=1, zorder=4)

    # variable arrows (biplot): direction and weight of each variable
    scale = 0.8 * min(s[a].abs().quantile(0.99), s[b].abs().quantile(0.99))
    placed = []                      # label positions already used
    min_gap = 0.12 * scale           # labels closer than this get pushed apart
    for var in L.index:
        x_, y_ = L.loc[var, a] * scale, L.loc[var, b] * scale
        ax.arrow(0, 0, x_, y_, color="black", width=0.01, head_width=0.08,
                 length_includes_head=True, zorder=5)
        lx, ly = x_ * 1.15, y_ * 1.15
        # arrows pointing the same way (e.g. systolic and diastolic BP):
        # move the label down until it no longer sits on another one
        while any(abs(lx - px) < 3 * min_gap and abs(ly - py) < min_gap
                  for px, py in placed):
            ly -= min_gap
        placed.append((lx, ly))
        ax.text(lx, ly, var, fontsize=10, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    lim_a = s[a].abs().quantile(0.995) * 1.1
    lim_b = s[b].abs().quantile(0.995) * 1.1
    ax.set_xlim(-lim_a, lim_a)
    ax.set_ylim(-lim_b, lim_b)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ex = res["explained"]
    ax.set_xlabel(f"{a} ({100 * ex[a]:.0f}% of variance)")
    ax.set_ylabel(f"{b} ({100 * ex[b]:.0f}% of variance)")
    ax.set_title(f"Children in PCA space, by diagnosis\n{res['label']}  |  "
                 "X = group mean, arrows = variable loadings")
    leg = ax.legend(loc="upper right", fontsize=9, markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    save(fig, fname)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_DIR / name}")


# ------------------------------------------------------------------- main
def main():
    df = pd.read_csv("data/UCMF_analysis.csv")

    # main result: all variables, complete rows only
    with_bp = run_pca(df, ["idade", "fc", "pa_sistolica", "pa_diastolica", "bmiz", "haz"],
                      "With BP (complete rows only)")
    # robustness check: without BP, more children
    without_bp = run_pca(df, ["idade", "fc", "bmiz", "haz"], "Without BP")

    # figures for the main run
    plot_scree(with_bp, "scree_with_bp.png")
    plot_loadings(with_bp, "loadings_with_bp.png")
    plot_scores(with_bp, "scores_pc1_pc2_with_bp.png")

    # loadings of the robustness check, to compare side by side in the report
    plot_loadings(without_bp, "loadings_without_bp.png")

    # tables for the report
    RES_DIR.mkdir(exist_ok=True)
    for res, tag in [(with_bp, "with_bp"), (without_bp, "without_bp")]:
        res["loadings"].round(3).to_csv(RES_DIR / f"pca_loadings_{tag}.csv")
        res["explained"].round(4).to_csv(RES_DIR / f"pca_explained_{tag}.csv",
                                         header=["explained_variance_ratio"])


if __name__ == "__main__":
    main()
