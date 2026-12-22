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

# %% create  and apply prepocessing pipeline for vulcano plot to metabolites

set_config(transform_output="pandas")

# pipeline (scaling is needed for PCA)
feature_pipeline = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        ("scale", StandardScaler()),
    ]
)

# apply pipeline to features cols
#df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])

# create a dataframe with only BA-B and CO-B samples for PCA
df_ba_hc = df[df["Sample Type"].isin(["BA-B", "CO-B"])]

# fit the pipeline to the BA-B and CO-B samples and transform the data
df_ba_hc[feature_cols] = feature_pipeline.fit_transform(df_ba_hc[feature_cols])

# %% create PCA
pca = PCA(n_components=2)

pcs = pca.fit_transform(df_ba_hc[feature_cols])
exp_var = pca.explained_variance_ratio_

df_pca = pd.concat(
    [
        df_ba_hc[meta_cols],
        pcs,
    ],
    axis=1,
)
df_pca
# %%
color_map = {
    "BA-B": "#d62728",  # red
    "CO-B": "#1f77b4",  # blue
    "BA-OP": "#d826cc",  # purple
}

fig, axes = plt.subplots(
    figsize=(8.5, 16),
    nrows=2,
    ncols=1,
    constrained_layout=True,
)
ax = axes[0]
for g in ["BA-B", "CO-B"]:
    mask = df_pca["Sample Type"] == g
    ax.scatter(
        df_pca.loc[mask, "pca0"],
        df_pca.loc[mask, "pca1"],
        c=color_map[g],
        marker="x",
        s=60,
        label=g,
    )

ax.legend()
ax.set_title(f"PCA: {"BA at Birth"} vs {"Healthy Control at Birth"}")
ax.set_xlabel(f"PC1 ({exp_var[0]:.2f} variance explained)")
ax.set_ylabel(f"PC2 ({exp_var[1]:.2f} variance explained)")

# create a dataframe with only BA-B and BA-OP samples for PCA
df_ba_ba_op = df[df["Sample Type"].isin(["BA-B", "BA-OP"])]


# exclude samples that have pairs in the BA_OP group from the BA_B group
df_ba_ba_op = df_ba_ba_op.drop(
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
    axis=0)

# fit the pipeline to the BA-B and BA-OP samples and transform the data
df_ba_ba_op[feature_cols] = feature_pipeline.fit_transform(df_ba_ba_op[feature_cols])

pca = PCA(n_components=2)
pcs = pca.fit_transform(df_ba_ba_op[feature_cols])
exp_var = pca.explained_variance_ratio_

df_pca = pd.concat(
    [
        df_ba_ba_op[meta_cols],
        pcs,
    ],
    axis=1,
)
ax = axes[1]

for g in ["BA-B", "BA-OP"]:
    mask = df_pca["Sample Type"] == g
    ax.scatter(
        df_pca.loc[mask, "pca0"],
        df_pca.loc[mask, "pca1"],
        c=color_map[g],
        marker="x",
        s=60,
        label=g,
    )

ax.legend()
ax.set_title(f"PCA: {"BA at Birth"} vs {"BA at Surgery"}")
ax.set_xlabel(f"PC1 ({exp_var[0]:.2f} variance explained)")
ax.set_ylabel(f"PC2 ({exp_var[1]:.2f} variance explained)")


plt.savefig("fig/pca.svg")
plt.savefig("fig/pca.png")
plt.show()
# %%
