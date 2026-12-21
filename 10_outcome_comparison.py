# %% ------------------ IMPORTS AND DATA ------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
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
rows = []
for metabolite in feature_cols:
    g1 = native_liver[metabolite].dropna()
    g2 = transplant_death[metabolite].dropna()
    if g1.empty or g2.empty:
        continue
    u, p = mannwhitneyu(g1, g2, alternative="two-sided")
    rows.append([metabolite, len(g1), len(g2), u, p])

results_outcome = pd.DataFrame(
    rows, columns=["Metabolite", "n_native_liver", "n_transplant_death", "U", "p_raw"]
).set_index("Metabolite")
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
    ax.set_title(f"{metabolite} (q = {top10_out.loc[metabolite, 'q_value']:.3f})")
    ax.set_xlabel("Clinical outcome")
    ax.set_ylabel(metabolite)

for ax in axes.flat[len(top10_out):]:
    ax.remove()

(root / "fig").mkdir(exist_ok=True)
fig.savefig(root / "fig/outcome_comparison.svg")
fig.savefig(root / "fig/outcome_comparison.png", dpi=300)
plt.show()
