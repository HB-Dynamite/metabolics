#%%
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

from data_import import load_metabolomics

# %% Load the data and align the same 11 pairs as in the paired plots.
root = Path(__file__).resolve().parent
df, feature_cols, _, _, class_mapping = load_metabolomics(
    root / "data/data.xlsx", threshold=0.5, censoring=True
)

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

birth_ids, kpe_ids = zip(*paired_samples)
birth = np.log2(df.loc[list(birth_ids), feature_cols].to_numpy())
kpe = np.log2(df.loc[list(kpe_ids), feature_cols].to_numpy())

# %% Use complete pairs per metabolite for both the test and the fold change.
differences = kpe - birth
pvals = ttest_rel(kpe, birth, axis=0, nan_policy="omit").pvalue
results = pd.DataFrame({
    "Metabolite": feature_cols,
    "log2FC": np.nanmean(differences, axis=0),
    "pval": pvals,
    "n_pairs": np.sum(~np.isnan(differences), axis=0),
})

valid = results["pval"].notna()
results.loc[valid, "a_p_vals"] = multipletests(pvals[valid], method="fdr_bh")[1]
results["sig_sec"] = results["a_p_vals"] <= 0.05
results["sig_prim"] = results["sig_sec"] & (results["log2FC"].abs() >= 0.58)
results["class"] = results["Metabolite"].map(class_mapping)

# %% Export all features, including those below the significance thresholds.
output_path = root / "output/metabolomics_paired_differential.xlsx"
output_path.parent.mkdir(exist_ok=True)
columns = ["Metabolite", "log2FC", "pval", "a_p_vals", "sig_prim", "sig_sec", "class", "n_pairs"]
results[columns].to_excel(output_path, sheet_name="BA_vs_OP_paired", index=False)
print(f"Results exported to {output_path}")
