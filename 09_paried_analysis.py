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

# for PCA
from sklearn.decomposition import PCA

# import custom data import
from data_import import load_metabolomics

# import stats tests
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

# Plot settings
plt.rcParams.update({
    "font.size": 14,        # General font size
    "axes.titlesize": 18,   # Plot titles
    "axes.labelsize": 16,   # Axis labels
    "xtick.labelsize": 14,  # X-axis numbers
    "ytick.labelsize": 14,  # Y-axis numbers
    "legend.fontsize": 13,  # Legend
})

# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    threshold=0.5,
    censoring=True,
)

# %%
df = df.filter(
    items=[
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
        "035_BA-OP",
        "037_BA-OP",
        "038_BA-OP",
        "029_BA-OP",
        "046_BA-OP",
        "115_BA-OP",
        "111_BA-OP",
        "118_BA-OP",
        "122_BA-OP",
        "045_BA-OP",
        "102_BA-OP",
    ],
    axis=0,
)
# %%
df.describe()

# %%

paired_samples = [
    ("034_BA-Geburt", "035_BA-OP"),
    ("041_BA-Geburt", "037_BA-OP"),
    ("047_BA-Geburt", "038_BA-OP"),
    ("052_BA-Geburt", "029_BA-OP"),
    ("053_BA-Geburt", "046_BA-OP"),
    ("120_BA-Geburt", "115_BA-OP"),
    ("123_BA-Geburt", "111_BA-OP"),
    ("129_BA-Geburt", "118_BA-OP"),
    ("130_BA-Geburt", "122_BA-OP"),
    ("048_BA-Geburt", "045_BA-OP"),
    ("107_BA-Geburt", "102_BA-OP"),
]

# %% create  and apply prepocessing pipeline for vulcano plot to metabolites

set_config(transform_output="pandas")

# pipeline (scaling is needed for PCA)
feature_pipeline = Pipeline(
    [
        # ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        # ("scale", StandardScaler()),
    ]
)

# apply pipeline to features cols
df_og = df.copy()
df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


color_map = {
    "BA-B": "#d62728",  # red
    "CO-B": "#1f77b4",  # blue
    "BA-OP": "#d826cc",  # purple
}

# %%

# %% Order the dataframes:

birth_ids = [pair[0] for pair in paired_samples]
op_ids = [pair[1] for pair in paired_samples]

df_birth_og = df_og.loc[birth_ids]
df_op_og = df_og.loc[op_ids]

df_birth = df.loc[birth_ids]
df_op = df.loc[op_ids]

# Rows follow paired_samples, since birth and KPE have different sample IDs.
# calculate the difference between KPE and birth for each metabolite for each pair
paired_diff = df_op[feature_cols].to_numpy() - df_birth[feature_cols].to_numpy()

# calculate log2 fold change for each metabolite for each pair (KPE relative to birth)
# then mean across all pairs for each metabolite
log2fc = pd.Series(np.nanmean(paired_diff, axis=0), index=feature_cols)

# calculate the number of pairs for each metabolite (non-NaN values)
n_pairs = pd.Series(np.sum(~np.isnan(paired_diff), axis=0), index=feature_cols)
# %%


p_vals_dict = {}
for feature in feature_cols:
    # use paired t-test to calculate p-value for each metabolite between birth and KPE
    stat, p_val = ttest_rel(df_birth[feature], 
                            df_op[feature], 
                            nan_policy="omit"
                            )

    p_vals_dict[feature] = p_val

# FDR correction
p_adjust_method = "fdr_bh"
adjusted_p_vals = multipletests(
    list(p_vals_dict.values()), method=p_adjust_method
)[1]
adjusted_p_vals_dict = dict(zip(feature_cols, adjusted_p_vals))
# %%


# create a dataframe from the p values, adjusted p-values and log2 fold changes
volcano_df = pd.DataFrame(
    {
        "p_val": pd.Series(p_vals_dict),
        "a_p_vals": pd.Series(adjusted_p_vals_dict),
        "log2FC": log2fc,
        "n_pairs": n_pairs,
    }
)


fig, axes = plt.subplots(
    figsize=(8.5, 8),
    nrows=1,
    ncols=1,
    constrained_layout=True,
)

# plt.subplot(2, 1, 2)
ax = axes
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
ax.set_title(f"Paried volcano: {"BA at Surgery"} vs {"BA at Birth"}")
ax.legend()

# plt.tight_layout()
# plt.savefig("fig/vulcano_BA_OP.svg")
# plt.savefig("fig/vulcano_BA_OP.png")
plt.savefig("fig/paired_volcano.svg")
plt.savefig("fig/paired_volcano.png")
plt.show()
# %%


volcano_hits = volcano_df[(volcano_df["a_p_vals"] <= 0.05) & 
                          (np.abs(volcano_df["log2FC"]) >= 0.58)]
relevant_metabolites = volcano_hits.index.tolist()

n = len(relevant_metabolites)
cols = 6
rows = int(np.ceil(n / cols))
print(n, rows, cols)

print(df_birth_og.loc[birth_ids[0], relevant_metabolites[0]])

print(df_birth_og[relevant_metabolites].isna().sum().sum())
print(df_op_og[relevant_metabolites].isna().sum().sum())

# %%
fig, axes = plt.subplots(rows, cols, figsize=(cols * 5 + 1, rows * 4 + 1))
axes = axes.flatten()

for i, feature in enumerate(relevant_metabolites):
    print(feature)
    ax = axes[i]
    for birth_id, op_id in paired_samples:
        birth_value = df_birth_og.loc[birth_id, feature]
        op_value = df_op_og.loc[op_id, feature]
        # print(feature, birth_value, op_value)

        ax.plot([0, 1], [birth_value, op_value], marker="o", color="gray", alpha=0.5)
        ax.text(
            0,
            birth_value,
            birth_id,
            fontsize=5,
            verticalalignment="center",
            horizontalalignment="right",
        )
        ax.text(
            1,
            op_value,
            op_id,
            fontsize=5,
            verticalalignment="center",
            horizontalalignment="left",
        )
    ax.set_title(f"{feature}")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Birth", "Surgery"])
    ax.set_ylabel("Value")
# plt.tight_layout()
for i in range(len(relevant_metabolites), len(axes)):
    fig.delaxes(axes[i])
fig.tight_layout()
fig.savefig("fig/paired_analysis.png", dpi=300)
fig.savefig("fig/paired_analysis.svg", dpi=300)
plt.show()


# %%
