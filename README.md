# Metabolomics Analysis Repo

This repository contains a metabolomics analysis pipeline for biliary atresia (BA). The scripts generate exploratory plots, differential analysis summaries, and paired analyses for birth vs surgery samples.

## Contents

- `data_import.py`: shared loader and preprocessing helper used by most scripts.
- `environment.yml`: Conda environment definition for the analysis stack.
- `01_vulcano_plots.py`: volcano plots for BA vs control and BA birth vs surgery.
- `02_pca_plots.py`: PCA plots for the main sample group comparisons.
- `03_heatmaps.py`: class-based heatmaps with z-scored features.
- `04_differential.py`: differential testing and Excel export of results.
- `05_Clustermaps.py`: clustered heatmaps for the main comparisons.
- `06_Analyze_subtypes.py`: outcome and BA type association testing.
- `07_Screening_model.py`: screening / classification model with feature selection.
- `08_paired_pca.py`: paired PCA visualization with subject-level arrows.
- `09_paried_analysis.py`: paired sample testing and feature-level plots.
- `10_outcome_comparison.py`: clinical outcome comparison and boxplots for Supplementary Marterials.
- `data/`: input data folder.
- `fig/`: generated figures.
- `output/`: exported outputs.
- `old/`: archived scripts.

## Data

Data is expected at `data/data.xlsx`.

The loader in `data_import.py` expects two sheets:

- `Tabelle1`
- `OUTCOME`

## Requirements

The project uses Conda and Python with the standard scientific Python stack:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `scipy`
- `statsmodels`
- `openpyxl`
- `feature_engine`
- `jupyter` and `jupyterlab` for notebook-style work

## Setup

Create the Conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate BA
```

## Running the analyses

Run the individual scripts from the repository root. Create the figure and output directories first if needed.

```bash
mkdir -p fig output
python 01_vulcano_plots.py
python 02_pca_plots.py
python 03_heatmaps.py
python 04_differential.py
python 05_Clustermaps.py
python 06_Analyze_subtypes.py
python 07_Screening_model.py
python 08_paired_pca.py
python 09_paried_analysis.py
python 10_outcome_comparison.py
```
