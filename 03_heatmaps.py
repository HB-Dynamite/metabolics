# %% ------------------ IMPORTS ------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize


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

# add a few parameters

# we will clip the z-scores to avoid extreme values in the heatmap
upper_z_clip = 4
lower_z_clip = -4

# Preprocessing pipeline for features
feature_pipeline = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        ("scale", StandardScaler()),  # z-score normalisation
        ("clip", FunctionTransformer(lambda x: x.clip(lower_z_clip, upper_z_clip))),
    ]
)

df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])


# %% ------------------ SUBSET FOR HEATMAPS ------------------
groups = ["CO-B", "BA-B", "BA-OP"]  # HC, BA birth, BA operation
df = df[df["Sample Type"].isin(groups)]


# %%
desired_order = ["CO-B", "BA-B", "BA-OP"]
df["Sample Type"] = pd.Categorical(
    df["Sample Type"], categories=desired_order, ordered=True
)
df = df.sort_values("Sample Type")

# set group for pc based indidcators
#

pc_indicators = [
    "Total PC",
    "Total lysoPC / Total PC",
    "Total SM / Total PC",
    "Total PC aa",
    "Total PC ae",
    "Total lysoPC",
]

for va in pc_indicators:
    class_mapping[va] = "Glycerophospholipids"

for var in feature_cols:
    if class_mapping[var] in ["Biogenic Amines", "Metabolism Indicators"]:
        class_mapping[var] = "Biogenic Amines and Others"


# %%
# Create one df per class in a dict
classes = set(class_mapping.values())

dfs_by_class = {
    cls: df[[col for col, c in class_mapping.items() if c == cls]] for cls in classes
}
# adaptiosn for plooting
norm = Normalize(vmin=lower_z_clip, vmax=upper_z_clip)

# ---- Create ONE shared colorbar (dummy mappable) ----
sm = plt.cm.ScalarMappable(cmap="vlag", norm=norm)
sm.set_array([])

fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(15, 20))
ax = axs.flatten()
for i, class_ in enumerate(classes):

    # class change boundaries
    cat_positions = (
        df["Sample Type"].ne(df["Sample Type"].shift()).to_numpy().nonzero()[0]
    )

    # + add final boundary at the end of samples
    cat_positions = np.append(cat_positions, len(df))

    print(f"dimensions of {class_} data: {dfs_by_class[class_].T.shape}")

    # number of rows (metabolites)
    n_rows = dfs_by_class[class_].T.shape[0]

    # plt.figure(figsize=(10, 13))
    # create heatmap
    sns.heatmap(
        dfs_by_class[class_].T,
        cmap="vlag",
        # cbar_kws={"label": "z-score"},
        cbar=False,
        xticklabels=False,
        center=0,
        ax=ax[i],
    )
    # Tick positions shifted by +0.5
    ytick_positions = np.arange(n_rows) + 0.5
    # set all ticks
    ax[i].set_yticks(ytick_positions)

    ax[i].set_yticklabels(
        dfs_by_class[class_].T.index,
        fontsize=8,
    )

    # Draw vertical separators
    for p in cat_positions[:-1]:  # skip final one
        ax[i].axvline(p, color="black", linewidth=3)

    # ----- ADD CLASS LABELS -----
    sample_types = df["Sample Type"].tolist()

    # Identify unique classes in order
    unique_classes = []
    for pos in cat_positions[:-1]:
        unique_classes.append(df["Sample Type"].iloc[pos])

    # compute x positions centered in each segment
    label_positions = []
    for j in range(len(cat_positions) - 1):
        start = cat_positions[j]
        end = cat_positions[j + 1]
        center = (start + end) / 2
        label_positions.append(center)

    # Add the x-axis labels
    ax[i].set_xticks(label_positions)
    ax[i].set_xticklabels(unique_classes, rotation=45, ha="right")

    # ax[i].set_title(f"Z-score Heatmap: {class_}")
    ax[i].set_title(f"{class_}")
    # ax[i].set_xlabel("Patient Groups")
    # ax[i].set_ylabel(f"{class_}")

    # plt.tight_layout()
    # plt.savefig(f"fig/heatmap_{class_}.svg")
    # plt.savefig(f"fig/heatmap_{class_}.png")
    # plt.show()

# ---- Add ONE colorbar for the whole figure ----
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
# [left, bottom, width, height] in figure coords

fig.colorbar(sm, cax=cbar_ax)

plt.subplots_adjust(
    wspace=0.45, hspace=0.15  # space between columns  # space between rows
)

plt.suptitle("Metabolomics Z-score Heatmaps by Class", fontsize=16, y=0.92)
fig.savefig("fig/heatmap_all_classes.svg")
fig.savefig("fig/heatmap_all_classes.png")
# %%
