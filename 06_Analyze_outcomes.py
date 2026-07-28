# %% ------------------ IMPORTS ------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn import set_config

# statistics
from statsmodels.stats.multitest import multipletests
import scipy.stats as stats

# import custom data import
from data_import import load_metabolomics

# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    missing_threshold=0.5,
    censoring=False,
)

# %% ------------------ PREPROCESSING PIPELINE ------------------
set_config(transform_output="pandas")

feature_pipeline = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        # ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        # ("scale", StandardScaler()),  # z-score normalisation
    ]
)

df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


# create correlation of metabolites and BA types
results_kw = []

for metabolite in feature_cols:
    groups = [df[df["BA_type"] == s][metabolite].dropna() for s in ["S", "N", "Z"]]

    H, p_kw = stats.kruskal(*groups)
    results_kw.append([metabolite, p_kw])

results_kw = pd.DataFrame(
    results_kw,
    columns=[
        "Metabolite",
        "p_kw",
    ],
).set_index("Metabolite")

# create pairwise tests
pairs = [("S", "N"), ("S", "Z"), ("N", "Z")]

pairwise_results = []

for metabolite in feature_cols:
    for a, b in pairs:
        g1 = df[df["BA_type"] == a][metabolite].dropna()
        g2 = df[df["BA_type"] == b][metabolite].dropna()

        U, p_mwu = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        pairwise_results.append([metabolite, f"{a}vs{b}", p_mwu])

pairwise_df = pd.DataFrame(
    pairwise_results,
    columns=["Metabolite", "Comparison", "p_raw"],
).set_index("Metabolite")

# use p adjustmens
pairwise_df["q_value"] = multipletests(pairwise_df["p_raw"], method="fdr_bh")[1]
results_kw["q_value"] = multipletests(results_kw["p_kw"], method="fdr_bh")[1]

# selct top 10
top10_sub = results_kw.sort_values("p_kw").head(10)
print(top10_sub)

print(results_kw)

palette = {"S": "green", "N": "orange", "Z": "blue"}
fig, axs = plt.subplots(nrows=2, ncols=5, figsize=(20, 10))
axs = axs.flatten()
for ax, m in zip(axs, top10_sub.index):
    sns.boxplot(
        data=df,
        x="BA_type",
        hue="BA_type",
        y=m,
        palette=palette,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="BA_type",
        y=m,
        color="black",
        alpha=0.8,
        ax=ax,
    )
    ax.set_title(f"{m} (q = {results_kw.loc[m,"q_value"]:.3f})")
    ax.set_xlabel(" Form of BA")
    ax.set_ylabel(f"{m}")
plt.tight_layout()
plt.savefig("fig/boxplot_BA_type.svg")
plt.savefig("fig/boxplot_BA_type.png")
plt.show()
# %%

results_outcome = []

for metabolite in feature_cols:
    g1 = df[df["Outcome"] == 1][metabolite].dropna()
    g2 = df[df["Outcome"] == 2][metabolite].dropna()

    # Mann–Whitney U test
    U, p_mwu = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    results_outcome.append([metabolite, p_mwu])

results_outcome = pd.DataFrame(
    results_outcome,
    columns=["Metabolite", "p_raw"],
).set_index("Metabolite")

# FDR correction
results_outcome["q_value"] = multipletests(results_outcome["p_raw"], method="fdr_bh")[1]

# Select top 10 by raw p-value
top10_out = results_outcome.sort_values("p_raw").head(10)
print("\nTop 10 outcome metabolites:\n", top10_out)

# %% ------------------ PLOTTING OUTCOME PANEL (2×5) ------------------

palette_outcome = {1: "green", 2: "orange"}

fig, axs = plt.subplots(nrows=2, ncols=5, figsize=(20, 10))
axs = axs.flatten()

for ax, m in zip(axs, top10_out.index):
    sns.boxplot(
        data=df,
        x="Outcome",
        y=m,
        hue="Outcome",
        palette=palette_outcome,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="Outcome",
        y=m,
        color="black",
        alpha=0.7,
        ax=ax,
    )
    ax.set_title(f"{m} (q = {results_outcome.loc[m, 'q_value']:.3f})")
    ax.set_xlabel("Clinical outcome")
    ax.set_ylabel(m)

plt.tight_layout()
plt.savefig("fig/boxplot_Outcome_type.svg")
plt.savefig("fig/boxplot_Outcome_type.png")
plt.show()
# %%
