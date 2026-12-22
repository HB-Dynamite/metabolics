# %% ------------------ IMPORTS AND DATA ------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import bootstrap, kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from data_import import load_metabolomics

root = Path(__file__).resolve().parent
df, feature_cols, _, _, _ = load_metabolomics(
    root / "data/data.xlsx", threshold=0.5, censoring=True
)

# Only BA birth samples with a documented clinical outcome.
df = df.loc[(df["Sample Type"] == "BA-B") & df["Outcome"].isin([1, 2])]
native_liver = df.loc[df["Outcome"] == 1]
transplant_death = df.loc[df["Outcome"] == 2]

# %% ------------------ STATISTICAL TESTS ------------------
def eta_squared_kruskal(g1, g2):
    """Use the subtype analysis H-based estimator with two outcome groups."""
    h = kruskal(g1, g2).statistic
    return (h - 1) / (len(g1) + len(g2) - 2)


rng = np.random.default_rng(42)
rows = []
for metabolite in feature_cols:
    g1 = native_liver[metabolite].dropna()
    g2 = transplant_death[metabolite].dropna()
    if g1.empty or g2.empty:
        continue
    u, p = mannwhitneyu(g1, g2, alternative="two-sided")
    eta_squared = eta_squared_kruskal(g1, g2)
    ci = bootstrap(
        (g1, g2),
        statistic=eta_squared_kruskal,
        n_resamples=1000,
        confidence_level=0.95,
        method="percentile",
        paired=False,
        vectorized=False,
        rng=rng,
    ).confidence_interval
    # Apply the same reporting rule as in the subtype panel after resampling.
    rows.append({
        "Metabolite": metabolite,
        "n_native_liver": len(g1),
        "n_transplant_death": len(g2),
        "U": u,
        "p_raw": p,
        "Eta_squared": max(0, eta_squared),
        "Eta_squared_ci_lower": max(0, ci.low),
        "Eta_squared_ci_upper": max(0, ci.high),
    })

results_outcome = pd.DataFrame(rows).set_index("Metabolite")
results_outcome["q_value"] = multipletests(results_outcome["p_raw"], method="fdr_bh")[1]

# Rank by raw p-value after correcting across all tested metabolites.
top10_out = results_outcome.sort_values("p_raw").head(10)
print(top10_out.to_string())
print("Metabolites with q <= 0.05:", (results_outcome["q_value"] <= 0.05).sum())

# %% ------------------ SUPPLEMENTARY FIGURE 3 ------------------
np.random.seed(42)  # Reproducible horizontal jitter for individual observations.
palette = {1: "green", 2: "orange"}
fig, axes = plt.subplots(2, 5, figsize=(20, 10), layout="constrained")
for ax, metabolite in zip(axes.flat, top10_out.index):
    sns.boxplot(
        data=df, x="Outcome", y=metabolite, order=[1.0, 2.0], hue="Outcome",
        palette=palette, legend=False, whis=1.5, showfliers=False, ax=ax,
    )
    sns.stripplot(
        data=df, x="Outcome", y=metabolite, order=[1.0, 2.0],
        color="black", alpha=0.7, ax=ax,
    )
    result = top10_out.loc[metabolite]
    ax.set_title(
        f"{metabolite} (q = {result['q_value']:.3f})\n"
        f"η² = {result['Eta_squared']:.3f}\n"
        f"95% CI [{result['Eta_squared_ci_lower']:.3f}, "
        f"{result['Eta_squared_ci_upper']:.3f}]"
    )
    ax.set_xlabel("Clinical outcome")
    ax.set_ylabel(metabolite)

for ax in axes.flat[len(top10_out):]:
    ax.remove()

(root / "fig").mkdir(exist_ok=True)
fig.savefig(root / "fig/outcome_comparison.svg")
fig.savefig(root / "fig/outcome_comparison.png", dpi=300)
plt.show()
