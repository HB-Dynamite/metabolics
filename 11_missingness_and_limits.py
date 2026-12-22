from pathlib import Path

import pandas as pd

from data_import import eligible_features, load_metabolomics

# Include all features before filtering or LOD/2 substitution.
root = Path(__file__).resolve().parent
path = root / "data/data.xlsx"

df, features, _, limits, _ = load_metabolomics(path, threshold=1, include_amino=True, censoring=False)
limits = limits.loc[features, ["LOD", "LLOQ", "ULOQ"]].astype(float)

# Use the original assay classes, including H1 as a sugar.
table = limits.add_suffix(" (µM)")
table.insert(0, "Class", pd.read_excel(path, sheet_name="Tabelle1", index_col=0, usecols=[0, 1]).iloc[:, 0])
table.index.name = "Feature"
screening = eligible_features(df[features], limits, threshold=0.5)
comparison = [m for m in screening if table.loc[m, "Class"] != "Aminoacids"]
table["Group analyses"] = ["Yes" if m in comparison else "No" for m in features]
table["Screening"] = ["Yes" if m in screening else "No" for m in features]

summary = []
sheets = {}
groups = {"CO-B": "Controls", "BA-B": "BA birth", "BA-OP": "KPE"}
for code, group in groups.items():
    x = df.loc[df["Sample Type"] == code, features]
    counts = pd.DataFrame(index=features)
    counts["Missing"] = x.isna().sum()
    counts["Below LOD"] = x.lt(limits.LOD).sum().where(limits.LOD.notna())
    counts["Below LLOQ"] = x.lt(limits.LLOQ).sum().where(limits.LLOQ.notna())
    counts["Above ULOQ"] = x.gt(limits.ULOQ).sum().where(limits.ULOQ.notna())

    table[f"{group} missing (n={len(x)})"] = counts["Missing"]
    table[f"{group} missing %"] = counts["Missing"] * 100 / len(x)
    sheets[group] = counts.join((counts * 100 / len(x)).add_suffix(" %"))
    for panel, cols in [("All features", features), ("Group analyses", comparison)]:
        missing = counts.loc[cols, "Missing"].sum()
        total = len(x) * len(cols)
        summary.append([group, panel, len(x), len(cols), total, missing, 100 * missing / total])

overview = pd.DataFrame(summary, columns=["Group", "Panel", "Samples", "Features", "Total values", "Missing", "Missing %"])
(root / "output").mkdir(exist_ok=True)
with pd.ExcelWriter(root / "output/missingness_and_limits.xlsx") as writer:
    overview.to_excel(writer, sheet_name="Overview", index=False)
    table.to_excel(writer, sheet_name="Missingness and limits", na_rep="NA")
    for group, counts in sheets.items():
        counts.to_excel(writer, sheet_name=group, index_label="Feature", na_rep="NA")
