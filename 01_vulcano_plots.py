# %% import libaries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# for preprocessing
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn import set_config

# for stats tests
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# import custom data import
from data_import import load_metabolomics


# %% Plot settings
plt.rcParams.update({
    "font.size": 14,        # General font size
    "axes.titlesize": 18,   # Plot titles
    "axes.labelsize": 16,   # Axis labels
    "xtick.labelsize": 14,  # X-axis numbers
    "ytick.labelsize": 14,  # Y-axis numbers
    "legend.fontsize": 13,  # Legend
})

# set some variables
p_adjust_method = "fdr_bh"

# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    threshold=0.5,
    censoring=True,
)




# %% create  and apply prepocessing pipeline for vulcano plot to metabolites

set_config(transform_output="pandas")

# pipeline (scaling is not god for log2FC)
feature_pipeline = Pipeline(
    [
        # ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        # ("scale", StandardScaler()),
    ]
)

# apply pipeline to features cols
df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


# %%
# split into groups
BA_B = df[df["Sample Type"] == "BA-B"][feature_cols]
CO_B = df[df["Sample Type"] == "CO-B"][feature_cols]
BA_OP = df[df["Sample Type"] == "BA-OP"][feature_cols]

# remove samples that have pairs in the BA_OP group from the BA_B group
BA_B_reduced = BA_B.drop(
    index=[
        "034_BA-Geburt",
        "041_BA-Geburt",
        "047_BA-Geburt",
        "052_BA-Geburt",
        "053_BA-Geburt",
        "120_BA-Geburt",
        "123_BA-Geburt",
        "129_BA-Geburt",
        "130_BA-Geburt",
        "048_BA-Geburt",
        "107_BA-Geburt",
    ],
    axis=0,
)


print(f"BA-B: {BA_B.shape}, CO-B: {CO_B.shape}, BA-OP: {BA_OP.shape}, BA-B reduced: {BA_B_reduced.shape}")

np_BA_B = BA_B.to_numpy()
np_CO_B = CO_B.to_numpy()
np_BA_OP = BA_OP.to_numpy()
np_BA_B_reduced = BA_B_reduced.to_numpy()

metabolites = feature_cols
# %% vulcano BA-Bvs  HC-B

# calc p and adjusted p values for BA_B vs. HC_B
log2fc = np.nanmean(np_BA_B, axis=0) - np.nanmean(np_CO_B, axis=0)

pvals = []
for i in range(len(feature_cols)):
    a = np_BA_B[:, i]
    b = np_CO_B[:, i]
    stat, p = ttest_ind(a, b, equal_var=False, nan_policy="omit")
    if np.isnan(p):
        p = 1.0
    pvals.append(p)

p_vals = np.array(pvals)

# FDR correction
adjusted_p_vals = multipletests(pvals, alpha=0.05, method=p_adjust_method)[1]
volcano_df = pd.DataFrame(
    {
        "Metabolite": metabolites,
        "log2FC": log2fc,
        "pval": pvals,
        "a_p_vals": adjusted_p_vals,
    }
)

fig, axes = plt.subplots(
    figsize=(8.5, 16),
    nrows=2,
    ncols=1,
    constrained_layout=True,
)

# scatter plot
ax = axes[0]
ax.scatter(
    volcano_df["log2FC"],
    -np.log10(volcano_df["a_p_vals"]),
    c="gray",
    alpha=0.6,
    s=30,
    label="not sig.",
)
# add significant points (q ≤ 0.05 and |log2FC| ≥ 0.58)
sig_higher = (volcano_df["a_p_vals"] <= 0.05) & (volcano_df["log2FC"] >= 0.58)
sig_lower = (volcano_df["a_p_vals"] <= 0.05) & (volcano_df["log2FC"] <= -0.58)
ax.scatter(
    volcano_df.loc[sig_higher, "log2FC"],
    -np.log10(volcano_df.loc[sig_higher, "a_p_vals"]),
    c="red",
    alpha=0.9,
    s=40,
    label="Up (sig.)",
)

ax.scatter(
    volcano_df.loc[sig_lower, "log2FC"],
    -np.log10(volcano_df.loc[sig_lower, "a_p_vals"]),
    c="blue",
    alpha=0.9,
    s=40,
    label="Down (sig.) ",
)

# add threshold lines
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-0.4, 24)
ax.axhline(-np.log10(0.05), linestyle="--", color="black")
ax.axvline(0.58, linestyle="--", color="black")
ax.axvline(-0.58, linestyle="--", color="black")
# add labels
ax.set_xlabel("log2 Fold Change")
ax.set_ylabel("-log10(adjusted-p-value)")
ax.set_title(f"Volcano: {"BA at Birth"} vs {"Healthy Control at Birth"}")
ax.legend()

# vulcano for BA-B-reduced vs BA-OP

# calc p and adjusted p values for BA_B vs. HC_B
log2fc = np.nanmean(np_BA_OP, axis=0) - np.nanmean(np_BA_B_reduced, axis=0)

pvals = []
for i in range(len(feature_cols)):
    a = np_BA_B_reduced[:, i]
    b = np_BA_OP[:, i]
    stat, p = ttest_ind(a, b, equal_var=False, nan_policy="omit")
    if np.isnan(p):
        p = 1.0
    pvals.append(p)

p_vals = np.array(pvals)

# FDR correction
adjusted_p_vals = multipletests(pvals, alpha=0.05, method=p_adjust_method)[1]


volcano_df = pd.DataFrame(
    {
        "Metabolite": metabolites,
        "log2FC": log2fc,
        "pval": pvals,
        "a_p_vals": adjusted_p_vals,
        "p_vals": p_vals,
    }
)


# plt.subplot(2, 1, 2)
ax = axes[1]
# scatter plot
ax.scatter(
    volcano_df["log2FC"],
    -np.log10(volcano_df["a_p_vals"]),
    c="gray",
    alpha=0.6,
    s=30,
    label="not sig.",
)

# add significant points (q ≤ 0.05 and |log2FC| ≥ 0.58)
sig_higher = (volcano_df["a_p_vals"] <= 0.05) & (volcano_df["log2FC"] >= 0.58)
sig_lower = (volcano_df["a_p_vals"] <= 0.05) & (volcano_df["log2FC"] <= -0.58)

ax.scatter(
    volcano_df.loc[sig_higher, "log2FC"],
    -np.log10(volcano_df.loc[sig_higher, "a_p_vals"]),
    c="red",
    alpha=0.9,
    s=40,
    label="Up (sig.)",
)

ax.scatter(
    volcano_df.loc[sig_lower, "log2FC"],
    -np.log10(volcano_df.loc[sig_lower, "a_p_vals"]),
    c="blue",
    alpha=0.9,
    s=40,
    label="Down (sig.)",
)

# add threshold lines
ax.axhline(-np.log10(0.05), linestyle="--", color="black")
ax.axvline(0.58, linestyle="--", color="black")
ax.axvline(-0.58, linestyle="--", color="black")
# add labels
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-0.4, 24)
ax.set_xlabel("log2 Fold Change")
ax.set_ylabel("-log10(adjusted-p-value)")
ax.set_title(f"Volcano: {"BA at Surgery"} vs {"BA at Birth"}")
ax.legend()

# plt.tight_layout()
# plt.savefig("fig/vulcano_BA_OP.svg")
# plt.savefig("fig/vulcano_BA_OP.png")
plt.savefig("fig/vulcano.svg")
plt.savefig("fig/vulcano.png")
plt.show()

# %%
