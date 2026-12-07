"""
Cluster analysis with a mixed-type distance: Gower distance + k-medoids (PAM).

Run from the project root:
    python3 src/analysis/clustering.py
    python3 src/analysis/clustering.py --mode with-exam
    python3 src/analysis/clustering.py --mode without-exam

The default mode runs both variants and saves them to separate output files.

Steps
 1. choose the variables (numerical + categorical), target left OUT
 2. take a random sample (the Gower matrix grows with n^2)
 3. Gower distance matrix on the sample
 4. k-medoids (FasterPAM) for k = 2..8, silhouette to choose k
 5. assign every child to the nearest medoid (whole dataset)
 6. stability: cluster a second sample and compare (adjusted Rand index)
 7. profile each cluster, including the % of abnormal diagnoses
"""

import argparse
from pathlib import Path

import gower
import kmedoids
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

TARGET = "normal_x_anormal"
NUMERIC = ["idade", "fc", "bmiz", "haz"]
# sexo is left out: it has no relation with anything else (MI, regression) and,
# being binary, a mismatch counts a full 1 in Gower, so it splits the clusters
# into boys and girls. Add it back to check this yourself.
CATEGORICAL_EXAM = ["sopro", "b2", "pulsos", "motivo2_grupo", "sintomas"]
CATEGORICAL_WO_EXAM = ["motivo2_grupo", "sintomas"]
# same merges of rare categories as in the logistic regression
MERGE = {
    "sopro": {"SISTOLICO E DIASTOLICO": "OUTRO SOPRO",
              "DIASTOLICO": "OUTRO SOPRO",
              "CONTINUO": "OUTRO SOPRO"},
    "pulsos": {"FEMORAIS DIMINUIDOS": "DIMINUIDOS"},
}

SAMPLE_SIZE = 4000      # children used to build the clusters
K_RANGE = range(2, 9)   # numbers of clusters to try
K_CHOICE = None         # None = best silhouette; set a number to force k
SEED = 0

FIG_DIR = Path("figures/multivariate/clustering")
RES_DIR = Path("results/multivariate")


# ---------------------------------------------------------------- 1. data
def prepare_data(df, categorical):
    d = df[NUMERIC + categorical + [TARGET]].copy()
    for c in categorical:
        d[c] = d[c].astype("object").fillna("MISSING")
        if c in MERGE:
            d[c] = d[c].replace(MERGE[c])
    d = d.dropna(subset=NUMERIC)           # numerical: complete rows only
    return d

def gower_dist(a, categorical, b=None):
    """Gower distance; a and b are DataFrames with NUMERIC + CATEGORICAL columns."""
    columns = NUMERIC + categorical
    cat = np.array([c in categorical for c in columns])
    a = a[columns]
    b = None if b is None else b[columns]
    return gower.gower_matrix(a, b, cat_features=cat).astype(np.float64)

def variable_contribution(s, categorical, n=1000):
    """Share of the average Gower distance that comes from each variable.
    With equal weights, a variable can still dominate (e.g. categorical ones,
    where a mismatch counts a full 1)."""
    sub = s.sample(n=min(n, len(s)), random_state=SEED)
    contrib = {}
    for v in NUMERIC + categorical:
        m = gower.gower_matrix(sub[[v]], cat_features=np.array([v in categorical]))
        contrib[v] = m.mean()
    contrib = pd.Series(contrib)
    return (100 * contrib / contrib.sum()).sort_values(ascending=False)


# ------------------------------------------------------- 4. choosing k
def choose_k(D):
    rows, fits = [], {}
    for k in K_RANGE:
        fit = kmedoids.fasterpam(D, k, random_state=SEED)
        sil = silhouette_score(D, fit.labels, metric="precomputed")
        rows.append({"k": k, "silhouette": sil, "loss": fit.loss})
        fits[k] = fit
        print(f"k = {k}: silhouette = {sil:.3f}")
    sil_table = pd.DataFrame(rows)
    k = K_CHOICE or int(sil_table.loc[sil_table["silhouette"].idxmax(), "k"])
    print(f"chosen k = {k}")
    return k, fits[k], sil_table


# ------------------------------------------------ 5. assign every child
def assign(d_all, medoid_rows, categorical):
    """Each child goes to the cluster of its nearest medoid."""
    dist = gower_dist(d_all, categorical, medoid_rows)  # n_all x k
    return dist.argmin(axis=1)

# ----------------------------------------------------- 7. cluster profile
def profile(d, labels, categorical):
    d = d.assign(cluster=labels)
    rows = []
    for c, g in d.groupby("cluster"):
        row = {"cluster": c, "n": len(g), "pct_of_children": 100 * len(g) / len(d),
               "pct_abnormal": 100 * (g[TARGET] == "ANORMAL").mean()}
        for v in NUMERIC:
            row[f"{v}_median"] = g[v].median()
        for v in categorical:
            top = g[v].value_counts(normalize=True)
            row[f"{v}_most_common"] = f"{top.index[0]} ({100 * top.iloc[0]:.0f}%)"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- plots
def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_DIR / name}")


def plot_silhouette(sil_table, k, suffix):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sil_table["k"], sil_table["silhouette"], marker="o", color="#2c7fb8")
    ax.axvline(k, color="grey", linestyle="--", label=f"chosen k = {k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Average silhouette (Gower)")
    ax.set_title("Choosing the number of clusters")
    ax.legend()
    fig.tight_layout()
    save(fig, f"cluster_{suffix}_silhouette_by_k.png")


def plot_abnormal(prof, overall, suffix):
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(prof)), 4))
    labels = [f"Cluster {c}\n(n = {n})" for c, n in zip(prof["cluster"], prof["n"])]
    ax.bar(labels, prof["pct_abnormal"], color="#e6550d")
    ax.axhline(overall, color="black", linestyle="--",
               label=f"All children ({overall:.0f}%)")
    for i, v in enumerate(prof["pct_abnormal"]):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_ylabel("% with abnormal diagnosis")
    ax.set_ylim(0, 105)
    ax.set_title("Diagnosis by cluster (target not used to build the clusters)")
    ax.legend()
    fig.tight_layout()
    save(fig, f"cluster_{suffix}_abnormal_by_cluster.png")



def plot_profile_heatmap(d, labels, categorical, suffix):
    """What makes each cluster different: numerical medians (standardized)
    and the share of each category, compared with all children."""
    d = d.assign(cluster=labels)
    parts = {}
    for v in NUMERIC:
        z = (d[v] - d[v].mean()) / d[v].std()
        parts[f"{v} (median z)"] = z.groupby(d["cluster"]).median()
    for v in categorical:
        share = pd.crosstab(d["cluster"], d[v], normalize="index")
        overall = d[v].value_counts(normalize=True)
        # keep categories that differ clearly from the overall share
        diff = share - overall
        for cat in diff.columns[(diff.abs() > 0.10).any()]:
            parts[f"{v} = {cat} (share - overall)"] = diff[cat]
    table = pd.DataFrame(parts).T

    fig, ax = plt.subplots(figsize=(1.3 * table.shape[1] + 4, 0.38 * table.shape[0] + 2))
    lim = np.nanmax(np.abs(table.to_numpy()))
    im = ax.imshow(table.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [f"Cluster {c}" for c in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Above (red) / below (blue) all children")
    ax.set_title("Cluster profiles\n(numerical: median z-score; categorical: share minus overall share)")
    fig.tight_layout()
    save(fig, f"cluster_{suffix}_profiles.png")

def pcoa(D, n_components=2):
    """Principal coordinates analysis (classical MDS): the PCA equivalent for a
    distance matrix. Places the children on a plane so that the Gower
    distances are preserved as well as possible."""
    D2 = D ** 2
    B = -0.5 * (D2 - D2.mean(axis=0) - D2.mean(axis=1)[:, None] + D2.mean())
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    coords = vecs[:, :n_components] * np.sqrt(vals[:n_components])
    pct = 100 * vals[:n_components] / vals[vals > 0].sum()
    return coords, pct


def plot_cluster_map(D, labels, medoid_idx, sample, suffix):
    """Map of the clusters: each dot is a child of the sample, placed by PCoA.
    Left: colored by cluster. Right: the same map colored by diagnosis."""
    coords, pct = pcoa(D)
    rng = np.random.default_rng(SEED)
    # small jitter: categorical variables put many children on exactly the same spot
    jitter = rng.normal(0, 0.004, coords.shape)
    xy = coords + jitter
    k = len(medoid_idx)
    cmap = plt.get_cmap("tab10")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)

    for c in range(k):
        m = labels == c
        ax1.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.35, color=cmap(c % 10),
                    edgecolors="none", label=f"Cluster {c} (n = {m.sum()})")
    for c, i in enumerate(medoid_idx):
        ax1.scatter(*coords[i], s=220, marker="X", color=cmap(c % 10),
                    edgecolors="black", linewidths=1.2, zorder=5)
        ax1.annotate(str(c), coords[i], xytext=(6, 6), textcoords="offset points",
                     fontsize=11, fontweight="bold", zorder=6)
    ax1.set_title("Clusters (X = medoid, the 'typical child')")
    leg = ax1.legend(fontsize=8, markerscale=3, loc="best")
    for h in leg.legend_handles:
        h.set_alpha(1)

    y = sample[TARGET].to_numpy()
    for g, col in [("NORMAL", "#2c7fb8"), ("ANORMAL", "#e6550d")]:
        m = y == g
        ax2.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.35, color=col,
                    edgecolors="none", label=f"{g} (n = {m.sum()})")
    ax2.set_title("Same map, colored by diagnosis (not used to build the clusters)")
    leg = ax2.legend(fontsize=9, markerscale=3, loc="best")
    for h in leg.legend_handles:
        h.set_alpha(1)

    for ax in (ax1, ax2):
        ax.set_xlabel(f"Coordinate 1 ({pct[0]:.0f}% of the distance structure)")
    ax1.set_ylabel(f"Coordinate 2 ({pct[1]:.0f}% of the distance structure)")
    fig.suptitle(f"Map of the children by Gower distance (PCoA), {suffix.replace('_', ' ')}, "
                 f"sample of {len(sample)}")
    fig.tight_layout()
    save(fig, f"cluster_{suffix}_map.png")


# ------------------------------------------------------------------- main
def run_clustering(df, include_exam):
    categorical = CATEGORICAL_EXAM if include_exam else CATEGORICAL_WO_EXAM
    suffix = "with_exam" if include_exam else "without_exam"
    d = prepare_data(df, categorical)
    print(f"\n--- Clustering {suffix.replace('_', ' ')} ---")
    print(f"children with complete numerical data: {len(d)} of {len(df)}")

    # 2-3. sample + Gower matrix
    s1 = d.sample(n=min(SAMPLE_SIZE, len(d)), random_state=SEED)
    D1 = gower_dist(s1, categorical=categorical)
    print(f"Gower matrix: {D1.shape[0]} x {D1.shape[1]}")

    contrib = variable_contribution(s1, categorical)
    print("share of the Gower distance from each variable (%):")
    print(contrib.round(1).to_string())

    # 4. k-medoids for several k, choose k by silhouette
    k, fit, sil_table = choose_k(D1)
    medoids = s1.iloc[fit.medoids]

    # 5. every child -> nearest medoid
    labels_all = assign(d, medoids, categorical)

    # 6. stability: independent second sample, clustered on its own
    rest = d.drop(index=s1.index)
    s2 = rest.sample(n=min(SAMPLE_SIZE, len(rest)), random_state=SEED + 1)
    fit2 = kmedoids.fasterpam(
        gower_dist(s2, categorical=categorical), k, random_state=SEED
    )
    ari = adjusted_rand_score(fit2.labels, assign(s2, medoids, categorical))
    print(f"stability (adjusted Rand index between the two samples): {ari:.2f}")

    # 7. profiles
    prof = profile(d, labels_all, categorical)
    overall = 100 * (d[TARGET] == "ANORMAL").mean()
    pd.set_option("display.width", 200)
    print(prof.round(1).to_string(index=False))

    RES_DIR.mkdir(exist_ok=True)
    sil_table.round(4).to_csv(RES_DIR / f"cluster_{suffix}_silhouette.csv", index=False)
    prof.round(2).to_csv(RES_DIR / f"cluster_{suffix}_profile.csv", index=False)
    contrib.round(2).to_csv(
        RES_DIR / f"cluster_{suffix}_variable_contribution.csv",
        header=["pct_of_distance"],
    )
    medoids.assign(cluster=range(k)).to_csv(
        RES_DIR / f"cluster_{suffix}_medoids.csv", index=False
    )

    plot_silhouette(sil_table, k, suffix)
    plot_abnormal(prof, overall, suffix)
    plot_profile_heatmap(d, labels_all, categorical, suffix)
    plot_cluster_map(D1, fit.labels, fit.medoids, s1, suffix)


def main():
    parser = argparse.ArgumentParser(
        description="Cluster children with or without exam variables."
    )
    parser.add_argument(
        "--mode",
        choices=("both", "with-exam", "without-exam"),
        default="both",
        help="which variable set to use (default: both)",
    )
    mode = parser.parse_args().mode
    df = pd.read_csv("data/UCMF_analysis.csv")

    modes = (True, False) if mode == "both" else (mode == "with-exam",)
    for include_exam in modes:
        run_clustering(df, include_exam)


if __name__ == "__main__":
    main()
