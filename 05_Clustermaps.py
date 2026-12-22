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

# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    threshold=0.5,
    censoring=True,
)

# %% ------------------ PREPROCESSING PIPELINE ------------------
set_config(transform_output="pandas")

feature_pipeline = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        ("scale", StandardScaler()),  # z-score normalisation
    ]
)

# %% ------------------ SUBSET FOR HEATMAPS ------------------
groups = ["CO-B", "BA-B", "BA-OP"]  # HC, BA birth, BA operation
df_heat = df[df["Sample Type"].isin(groups)]


# %%
desired_order = ["CO-B", "BA-B", "BA-OP"]
df_heat["Sample Type"] = pd.Categorical(
    df_heat["Sample Type"], categories=desired_order, ordered=True
)
df_heat = df_heat.sort_values("Sample Type")


df_BA_vs_CO = df[df["Sample Type"].isin(["BA-B", "CO-B"])]
df_B_vs_OP = df[df["Sample Type"].isin(["BA-B", "BA-OP"])]

# Match the independent PCA comparison by excluding paired birth samples only.
df_B_vs_OP = df_B_vs_OP.drop(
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
    ]
)

X = df[feature_cols]
# Fit imputation and scaling separately on each comparison cohort.
X_BA_vs_CO = feature_pipeline.fit_transform(df_BA_vs_CO[feature_cols])
X_B_vs_OP = feature_pipeline.fit_transform(df_B_vs_OP[feature_cols])


# %% ------------------ SAMPLE TYPE COLORS ------------------
color_map = {"CO-B": "#2825f8", "BA-B": "#d62728", "BA-OP": "#d826cc"}
# build row_colors
row_colors = df_heat["Sample Type"].map(color_map)


# %% ------------------ HEATMAP (CLUSTERED) (BA-B vs. CO-B) ------------------

clustermap = sns.clustermap(
    X_BA_vs_CO,
    cmap="vlag",
    row_colors=row_colors,
    xticklabels=False,
    yticklabels=False,
    figsize=(14, 10),
    center=0,
    vmin=-4,
    vmax=4,
)
fig = clustermap.figure

fig.text(
    0.5,
    1.02,
    "Hierarchical Clustered Heatmap: BA vs CO",
    ha="center",
    va="bottom",
    fontsize=18,
)

fig.savefig("fig/cluster_BA_CO.svg", bbox_inches="tight")
fig.savefig("fig/cluster_BA_CO.png", bbox_inches="tight")

plt.show()

# %% ------------------ HEATMAP (CLUSTERED) (BA-B vs. BA-OP) ------------------

clustermap = sns.clustermap(
    X_B_vs_OP,
    cmap="vlag",
    row_colors=row_colors,
    xticklabels=False,
    yticklabels=False,
    figsize=(14, 10),
    center=0,
    vmin=-4,
    vmax=4,
)

fig = clustermap.figure

fig.text(
    0.5,
    1.02,
    "Hierarchical Clustered Heatmap: BA vs OP",
    ha="center",
    va="bottom",
    fontsize=18,
)

fig.savefig("fig/cluster_BA_OP.svg", bbox_inches="tight")
fig.savefig("fig/cluster_BA_OP.png", bbox_inches="tight")

plt.show()
# %%
