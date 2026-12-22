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
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        ("scale", StandardScaler()),
    ]
)

# apply pipeline to features cols
df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


df_ba_ba_op = df[df["Sample Type"].isin(["BA-B", "BA-OP"])]

# %% create PCA
pca = PCA(n_components=2)
pcs = pca.fit_transform(df_ba_ba_op[feature_cols])
exp_var = pca.explained_variance_ratio_
print(exp_var)

# %%
pcs_df = pd.DataFrame(
    pcs,
    index=df_ba_ba_op.index,
    columns=["pca0", "pca1"],
)

df_pca = pd.concat(
    [
        df_ba_ba_op[meta_cols],
        pcs_df,
    ],
    axis=1,
)

color_map = {
    "BA-B": "#d62728",  # red
    "CO-B": "#1f77b4",  # blue
    "BA-OP": "#d826cc",  # purple
}


fig, ax = plt.subplots(
    figsize=(8.5, 8),
    nrows=1,
    ncols=1,
    constrained_layout=True,
)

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
for birth_id, op_id in paired_samples:
    x_birth = df_pca.loc[birth_id, "pca0"]
    y_birth = df_pca.loc[birth_id, "pca1"]
    x_op = df_pca.loc[op_id, "pca0"]
    y_op = df_pca.loc[op_id, "pca1"]

    # plt.text(
    #     x_birth,
    #     y_birth,
    #     birth_id.split("_")[0],
    #     fontsize=8,
    #     ha="right",
    #     va="bottom",
    #     color="gray",
    # )

    # plt.text(
    #     x_op,
    #     y_op,
    #     op_id.split("_")[0],
    #     fontsize=8,
    #     ha="left",
    #     va="top",
    #     color="gray",
    # )

    ax.arrow(
        x_birth,
        y_birth,
        x_op - x_birth,
        y_op - y_birth,
        head_width=0.1,
        head_length=0.1,
        fc="gray",
        ec="gray",
        alpha=0.5,
    )

ax.legend()
ax.set_title("Paired PCA: BA at Birth vs BA at Surgery")
ax.set_xlabel(f"PC1 ({exp_var[0]:.2f} variance explained)")
ax.set_ylabel(f"PC2 ({exp_var[1]:.2f} variance explained)")
fig.savefig("fig/pca_paired_BA_OP.svg")
fig.savefig("fig/pca_paired_BA_OP.png")
plt.show()
# %%
