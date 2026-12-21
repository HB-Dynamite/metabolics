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
    threshold=0.5,
    censoring=True,
)

# %% 
# ------------------ PREPROCESSING PIPELINE ------------------
set_config(transform_output="pandas")

feature_pipeline = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        # ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        # ("scale", StandardScaler()),  # z-score normalisation
    ]
)

df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


#%% 
# ------------------ STATISTICAL TESTS ------------------

# create function to claculate eta squared for Kruskal-Wallis test
def eta_squared_kruskal(*groups):
    H, _ = stats.kruskal(*groups)
    N = sum(len(group) for group in groups)
    return (H - len(groups) + 1) / (N - len(groups))

# cerate random number generator for reproducibility
rng = np.random.default_rng(42)


# create correlation of metabolites and BA types
results_dicts = []

for metabolite in feature_cols:
    groups = [df[df["BA_type"] == s][metabolite].dropna() for s in ["S", "N", "Z"]]

    H, p_kw = stats.kruskal(*groups)
    # results_kw.append([metabolite, p_kw])

    # claculate number of observations (can be different for each metabolite due to missing values)
    N = sum([len(group) for group in groups])
    
    # calculate eta squared for Kruskal-Wallis test
    Eta_squared = (H - len(groups) + 1) / (N - len(groups))

    #calcute bootstrap confidence intervals for eta squared
    bootstrap_eta_squared_lists = stats.bootstrap(
        data = tuple(groups),
        statistic=eta_squared_kruskal,
        n_resamples=1000,
        method="percentile",
        paired=False,
        vectorized=False,
        rng=rng
    )
    # get the confidence intervals
    ci_lower, ci_upper = bootstrap_eta_squared_lists.confidence_interval

    #store the results in a dictionary
    result_dict = {
        "Metabolite": metabolite,
        "p": p_kw,
        "Eta_squared": Eta_squared,
        "Eta_squared_ci_lower": ci_lower,
        "Eta_squared_ci_upper": ci_upper
    }
    results_dicts.append(result_dict)

#create dataframe from the results dictionaries
results_df = pd.DataFrame(results_dicts).set_index("Metabolite")

# account for multiple testing using FDR correction
results_df["q"] = multipletests(results_df["p"], method="fdr_bh")[1]

# reorder columns
results_df = results_df[["p", "q", "Eta_squared", "Eta_squared_ci_lower", "Eta_squared_ci_upper"]]


top_10_sub = results_df.sort_values("p").head(10)

top_10_sub = results_df.sort_values("p").head(10)
#%%
#------------------ PLOTTING BA TYPE PANEL  ------------------

palette = {"S": "green", "N": "orange", "Z": "blue"}
fig, axs = plt.subplots(nrows=2, ncols=5, figsize=(20, 10))
axs = axs.flatten()
for ax, m in zip(axs, top_10_sub.index):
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
    ax.set_title(f"{m} (q = {results_df.loc[m,'q']:.3f})")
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

# reorder columns
results_outcome = results_outcome[["p, "q_value"]]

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
