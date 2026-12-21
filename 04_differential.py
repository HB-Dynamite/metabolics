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

# pipeline (scaling is not god fpr log2FC)
feature_pipeline = Pipeline(
    [
        # ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x))),
        # ("scale", StandardScaler()),
    ]
)

# apply pipeline to features cols
df[feature_cols] = feature_pipeline.fit_transform(df[feature_cols])

df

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
analyize_df_BA_vs_CO = pd.DataFrame(
    {
        "Metabolite": metabolites,
        "log2FC": log2fc,
        "pval": pvals,
        "a_p_vals": adjusted_p_vals,
    }
)

# add significant points (q ≤ 0.05 and |log2FC| ≥ 0.58)

analyize_df_BA_vs_CO["sig_prim"] = (analyize_df_BA_vs_CO["a_p_vals"] <= 0.05) & (
    np.abs(analyize_df_BA_vs_CO["log2FC"]) >= 0.58
)

analyize_df_BA_vs_CO["sig_sec"] = analyize_df_BA_vs_CO["a_p_vals"] <= 0.05


analyize_df_BA_vs_CO["class"] = analyize_df_BA_vs_CO["Metabolite"].map(class_mapping)
analyize_df_BA_vs_CO

# %%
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


analyize_df_BA_vs_OP = pd.DataFrame(
    {
        "Metabolite": metabolites,
        "log2FC": log2fc,
        "pval": pvals,
        "a_p_vals": adjusted_p_vals,
        "p_vals": p_vals,
    }
)

# add significant points (q ≤ 0.05 and |log2FC| ≥ 0.58)
analyize_df_BA_vs_OP["sig_prim"] = (analyize_df_BA_vs_OP["a_p_vals"] <= 0.05) & (
    np.abs(analyize_df_BA_vs_OP["log2FC"]) >= 0.58
)
analyize_df_BA_vs_OP["sig_sec"] = analyize_df_BA_vs_OP["a_p_vals"] <= 0.05

analyize_df_BA_vs_OP["class"] = analyize_df_BA_vs_OP["Metabolite"].map(class_mapping)


# %% Export results to Excel
output_path = "output/metabolomics_differential.xlsx"

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    analyize_df_BA_vs_CO.to_excel(writer, sheet_name="BA_vs_CO", index=False)
    analyize_df_BA_vs_OP.to_excel(writer, sheet_name="BA_vs_OP", index=False)

print(f"Results exported to: {output_path}")
# %%
