import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from statsmodels.nonparametric.smoothers_lowess import lowess

def plot_correlation(df, x, y, xlabel=None, ylabel=None,
                     save_dir="figures/numerical_correlations", show=False):
    d = df[[x, y]].dropna()
    n = len(d)

    r, p_r = stats.pearsonr(d[x], d[y])
    rho, p_rho = stats.spearmanr(d[x], d[y])

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(d[x], d[y], s=8, alpha=0.1, color="grey", edgecolors="none")

    m, b = np.polyfit(d[x], d[y], 1)
    xs = np.linspace(d[x].min(), d[x].max(), 100)
    ax.plot(xs, m * xs + b, color="red", lw=2, label="Linear fit")

    frac = max(0.3, (d[x].value_counts().max() + 1) / n)
    lw = lowess(d[y], d[x], frac=frac, it=0)
    ax.plot(lw[:, 0], lw[:, 1], color="blue", lw=2, label="LOWESS")

    ax.text(0.98, 0.97,
            f"Pearson r = {r:.2f}\nSpearman ρ = {rho:.2f}\nn = {n}",
            transform=ax.transAxes, ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(f"{ylabel or y} vs {xlabel or x}")
    ax.legend(loc="lower left")
    fig.tight_layout()

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{x}_vs_{y}.png", dpi=150)

    if show:
        plt.show()
    plt.close(fig)   # frees memory when you run many pairs

    return {"x": x, "y": y, "n": n,
            "pearson_r": r, "pearson_p": p_r,
            "spearman_rho": rho, "spearman_p": p_rho}
    
def remove_effect(d, var, control, frac=0.3):
    # typical value for the control (age), computed for each child
    fitted = lowess(d[var], d[control], frac=frac, it=0, return_sorted=False)
    # what's left = difference from same-age peers
    return d[var] - fitted


def plot_partial(df, x, y, control="idade", xlabel=None, ylabel=None,
                 save_dir="figures/numerical_correlations", show=False):
    # 1. children with x, y and age all filled in
    d = df[[x, y, control]].dropna()

    # 2. remove age from both variables
    xr, yr = f"{x}_adj_{control}", f"{y}_adj_{control}"
    res = pd.DataFrame({xr: remove_effect(d, x, control),
                        yr: remove_effect(d, y, control)})

    # 3. normal correlation plot on what's left
    out = plot_correlation(res, xr, yr,
                           xlabel=f"{xlabel or x}, vs. same-age peers",
                           ylabel=f"{ylabel or y}, vs. same-age peers",
                           save_dir=save_dir, show=show)
    out.update({"x": x, "y": y, "controlled_for": control})
    return out
    
ANALYSES = [
    # Age as context
    ("idade", "fc", "Age (years)", "Heart Rate (bpm)", False),
    ("idade", "pa_sistolica", "Age (years)", "Systolic BP (mmHg)", False),
    ("idade", "pa_diastolica", "Age (years)", "Diastolic BP (mmHg)", False),
    # Body size and heart rate
    ("bmiz", "fc", "BMI z-score", "Heart Rate (bpm)", True),
    ("waz", "fc", "Weight z-score", "Heart Rate (bpm)", True),
    ("haz", "fc", "Height z-score", "Heart Rate (bpm)", True),
    ("imc", "fc", "IMC (raw)", "Heart Rate (bpm)", True),
    ("whz", "fc", "Weight-for-length z-score", "Heart Rate (bpm)", True),
    # Body size and blood pressure
    ("bmiz", "pa_sistolica", "BMI z-score", "Systolic BP (mmHg)", True),
    ("bmiz", "pa_diastolica", "BMI z-score", "Diastolic BP (mmHg)", True),
    ("haz", "pa_sistolica", "Height z-score", "Systolic BP (mmHg)", True),
    ("haz", "pa_diastolica", "Height z-score", "Diastolic BP (mmHg)", True),
    ("waz", "pa_sistolica", "Weight z-score", "Systolic BP (mmHg)", True),
    ("waz", "pa_diastolica", "Weight z-score", "Diastolic BP (mmHg)", True),
    # Vital signs among themselves
    ("fc", "pa_sistolica", "Heart Rate (bpm)", "Systolic BP (mmHg)", True),
    ("fc", "pa_diastolica", "Heart Rate (bpm)", "Diastolic BP (mmHg)", True),
    ("pa_sistolica", "pa_diastolica", "Systolic BP (mmHg)", "Diastolic BP (mmHg)", True),
    # Growth z-scores
    ("haz", "waz", "Height z-score", "Weight z-score", True),
    ("haz", "bmiz", "Height z-score", "BMI z-score", True),
    ("waz", "bmiz", "Weight z-score", "BMI z-score", True),
    # Sanity checks
    ("idade", "bmiz", "Age (years)", "BMI z-score", False),
    ("idade", "waz", "Age (years)", "Weight z-score", False),
    ("idade", "haz", "Age (years)", "Height z-score", False),
]


def main():
    df = pd.read_csv("data/UCMF_analysis.csv")
    results = []

    for x, y, xlabel, ylabel, control_for_age in ANALYSES:
        results.append(plot_correlation(df, x, y, xlabel=xlabel, ylabel=ylabel))

        if control_for_age:
            results.append(
                plot_partial(df, x, y, control="idade", xlabel=xlabel, ylabel=ylabel)
            )

    return results


if __name__ == "__main__":
    main()
