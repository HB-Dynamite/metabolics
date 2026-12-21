# %%
import pandas as pd
import numpy as np


def eligible_features(values, limit_df, threshold=0.5):
    """Return columns that have a fraction of missing or below-LOD values less than or equal to the threshold.
    Columns without an LOD are assessed on missingness alone.
    """
    lod = pd.to_numeric(limit_df["LOD"].reindex(values.columns)).fillna(-np.inf)
    below_lod = values.lt(lod, axis="columns")
    fraction = (values.isna() | below_lod).mean()
    eligible = fraction[fraction <= threshold].index.tolist()
    return eligible


def load_metabolomics(
    path, threshold=0.5, include_amino=False, censoring=False
):
    """
    Complete metabolomics data import pipeline.

    Steps:
    1. Load raw Excel
    2. Extract metabolite annotations (Class, LOD, LLOQ, ULOQ)
    3. Prepare limits table + class mapping
    4. Remove CH-B Samples
    5. Clean measurement matrix (remove Unnamed, transpose)
    6. Convert numeric data, remove zeros
    7. Exclude features exceeding threshold for missing and below-LOD
       values combined. Set to 1.0 to defer filtering to eligible_features in CV.
    8. Optionally replace numeric values below LOD with LOD/2. This does not
       affect step 7. LLOQ and ULOQ are annotations only.

    Returns:
        df_clean      cleaned measurement dataframe
        feature_cols  retained feature names
        meta_cols     metadata column names
        limit_df      LOD/LLOQ/ULOQ table indexed by metabolite
        class_mapping dict: metabolite -> class
    """
    # 1. Read raw data
    df_raw = pd.read_excel(path, sheet_name="Tabelle1")

    # 2. Extract annotation block (class, limits)
    annot = df_raw.iloc[6:, 0:8].copy()

    annot = annot.rename(
        columns={
            "Unnamed: 1": "Class",
            "Unnamed: 2": "LOD1",
            "Unnamed: 3": "LOD2",
            "Unnamed: 4": "ULOQ1",
            "Unnamed: 5": "ULOQ2",
            "Unnamed: 6": "LLOQ1",
            "Unnamed: 7": "LLOQ2",
        }
    )

    # Class mapping
    class_mapping = dict(zip(annot["Sample Identification"], annot["Class"]))
    # if not include_amino:
    #     class_mapping = {
    #         k: v for k, v in class_mapping.items() if "amino" not in v.lower()
    #     }

    # ---- Limit table ----
    limit_df = pd.DataFrame(
        {
            "metabolite": annot["Sample Identification"],
            "LOD": annot[["LOD1", "LOD2"]].max(axis=1),
            "ULOQ": annot[["ULOQ1", "ULOQ2"]].max(axis=1),
            "LLOQ": annot[["LLOQ1", "LLOQ2"]].min(axis=1),
        }
    )
    # print(limit_df)
    limit_df.replace(0, np.nan, inplace=True)
    limit_df = limit_df.set_index("metabolite")

    # 3. Clean measurement table
    df = df_raw.loc[:, ~df_raw.columns.str.contains("^Unnamed")]

    # transpose
    df = df.set_index(df.columns[0]).T

    # 4. remove CH-B Samples
    df = df[~(df["Sample Type"] == "CH-B")]

    # 5. Define metadata columns
    meta_cols = [
        # "Sample Identification",
        "Status",
        "Sample Group",
        "Sample Type",
        "Patient ID",
        "Gender",
        "Measurement Time",
    ]

    # Identify metabolite columns
    feature_cols = [c for c in df.columns if c not in meta_cols]

    if not include_amino:
        # identify amino acids
        amino_features = [c for c in feature_cols if class_mapping[c] == "Aminoacids"]
        # remove amino acids from feature list
        feature_cols = [c for c in feature_cols if c not in amino_features]
        # remove amino acids from class mapping
        for aa in amino_features:
            class_mapping.pop(aa)

    # Convert numeric columns
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # 6. Replace zero → NaN
    df[feature_cols] = df[feature_cols].replace(0, np.nan)

    # 7. Assess detection before substituting LOD/2.
    keep_features = eligible_features(df[feature_cols], limit_df, threshold)

    rm_features = [f for f in feature_cols if f not in keep_features]

    if rm_features:
        print(f"Excluded features with >{threshold:.1%} missing or below LOD: {rm_features}")

    df = df[keep_features + meta_cols]
    feature_cols = keep_features

    for key in rm_features:
        class_mapping.pop(key)

    # set type of H1 to metabolic indicators
    if "H1" in feature_cols:
        class_mapping["H1"] = "Metabolism Indicators"

    # 8. Apply censoring (optional)
    if censoring:
        for met in feature_cols:
            if met in limit_df.index:
                lod = limit_df.loc[met, "LOD"]
                if pd.notna(lod):
                    # Replace values below LOD with None 
                    df.loc[df[met] < lod, met] = lod / 2

    # load outcomes
    df_out = pd.read_excel(path, sheet_name="OUTCOME")
    df_out = df_out[["Sample Identification", "FU 1 NL, 2 LTX or death", "S/N/C"]]
    df_out = df_out.set_index("Sample Identification")
    df_out = df_out.rename(
        columns={
            "FU 1 NL, 2 LTX or death": "Outcome",
            "S/N/C": "BA_type",
        }
    )
    df = df.join(df_out)

    return df, feature_cols, meta_cols, limit_df, class_mapping


if __name__ == "__main__":
    load_metabolomics("data/data.xlsx")
# %%
