# %%
# ------------------ IMPORTS ------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pprint

# import fancy feature selector
from feature_engine.selection import MRMR


from pprint import pprint
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn import clone, set_config
from sklearn.metrics import roc_curve, roc_auc_score, auc, confusion_matrix
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.utils import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

from collections import Counter


# import custom data import
from data_import import load_metabolomics
# %%
# ------------------ Load Data ------------------


# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    threshold=0.5,
    censoring=True,
    include_amino=True,
)

# subset the data to only include BA-B and CO-B samples for the classification task
df = df[df["Sample Type"].isin(["BA-B", "CO-B"])]

# set the target variable
y = df["Sample Type"].map({"BA-B": 1, "CO-B": 0})
X = df[feature_cols]

# %%
# ------------------ Set up pipelines ------------------

lr = LogisticRegression(class_weight="balanced")

# option 1 for feature selection
kbest = SelectKBest(score_func=f_classif, k=5)

# option 2 for feature selection
sfs = SequentialFeatureSelector(
    estimator=lr,
    n_features_to_select=5,
    direction="forward",
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
)

# option 3 for feature selection
mrmr = MRMR(method="FCQ", max_features=10)

# set the output of the pipeline to be a pandas dataframe
set_config(transform_output="pandas")


feature_selection_pipe = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        ("scale", StandardScaler()),  # z-score normalisation
        # ("abs", FunctionTransformer(lambda x: np.abs(x))),
        # ("select", sfs),
        # ("select", kbest),
        ("select", mrmr),
        #("model", lr),
    ]
)

model_pipe = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        ("scale", StandardScaler()),  # z-score normalisation
        ("model", LogisticRegression()),
    ]
)


# %%
# ------------------ Nested Cross-Validation ------------------


# As we use nested cross-validation, we do not need to split the data into train and test sets here. The outer loop will handle the splitting of the data into training and testing sets for each fold.
# X, _, y, _ = train_test_split(df[feature_cols], y, test_size=0.2, random_state=42)

# create outer and inner cross-validation objects
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)


results = []  # list of dicts, one per fold

# store the out-of-fold predictions for each sample
oof_preds = np.full(len(X), np.nan)

# store the fold number for each sample
oof_fold = np.zeros(len(X), dtype=int)

outer_feature_counter = Counter()  # list to store selected features for each outer fold
all_inner_feature_counter = Counter()  # list to store selected features for each inner fold

# create the inner and outer cross-validation loops and create the individual models and save the results.
for fold, ( train_idx_outer, test_idx_outer) in enumerate(outer_cv.split(X, y)):

    X_train_outer, X_test_outer = X.iloc[train_idx_outer], X.iloc[test_idx_outer]
    y_train_outer, y_test_outer = y.iloc[train_idx_outer], y.iloc[test_idx_outer]

    inner_feature_counter= Counter()  # list to store selected features for each inner fold
    for train_idx_inner, test_idx_inner in inner_cv.split(X_train_outer, y_train_outer):

        # Set X_train for inner Fold and X_test for inner Fold
        X_train_inner, X_test_inner = (
            X_train_outer.iloc[train_idx_inner],
            X_train_outer.iloc[test_idx_inner],
        )
        # Set y_train for inner Fold and y_test for inner Fold
        y_train_inner, y_test_inner = (
            y_train_outer.iloc[train_idx_inner],
            y_train_outer.iloc[test_idx_inner],
        )
        # clone the feature selection pipeline for each inner fold
        selector = clone(feature_selection_pipe)

        # Fit pipeline
        selector.fit(X_train_inner, y_train_inner)

        # extract the selected features for the inner fold
        fold_features_selected = selector.named_steps["select"].get_feature_names_out()

        #update features counters
        inner_feature_counter.update(fold_features_selected)
        all_inner_feature_counter.update(fold_features_selected)

    #print(inner_feature_counter)

    # get the most common features selected across inner folds
    most_common_features = [feature for feature, count in inner_feature_counter.most_common(5)]
    outer_feature_counter.update(most_common_features)

    #train the models in the outer fold using the most common features selected in the inner folds
    X_train_outer_reduced = X_train_outer[most_common_features]
    X_test_outer_reduced = X_test_outer[most_common_features]

    outer_pipe = clone(model_pipe)
    outer_pipe.fit(X_train_outer_reduced, y_train_outer)

    # extract the coefficients of the model for the outer fold
    coefs = outer_pipe.named_steps["model"].coef_.ravel()
    intercept = outer_pipe.named_steps["model"].intercept_[0]

    coef_dict = dict(zip(most_common_features, coefs))

    # evaluate the model on the outer test set
    y_preds_outer = outer_pipe.predict_proba(X_test_outer_reduced)[:, 1]

    # save predictions and fold number for each sample predicted (we use these later to calculate the pooled AUC across all folds)
    oof_preds[test_idx_outer] = y_preds_outer
    oof_fold[test_idx_outer] = fold + 1

    # calculate the AUC for the outer fold
    fold_auc = roc_auc_score(y_test_outer, y_preds_outer)
    print(f"Fold {fold + 1} AUC: {fold_auc:.3f}")

    #append the results for the outer fold
    results.append(
        {
            "fold": fold + 1,
            "test_auc": fold_auc,
            "selected_features": most_common_features,
            "test_index": test_idx_outer,
            "test_preds": y_preds_outer,
            "coefficients": coef_dict,
            "intercept": intercept,
            "inner_feature_counter": dict(inner_feature_counter),
        }
    )
pprint(outer_feature_counter)
pprint(pd.DataFrame(results))

# %%
# ------------------ Feature Stability and Regression Coefficients ------------------

# %% Feature stability and regression coefficients

coef_df = pd.DataFrame(
    [res["coefficients"] for res in results]
)

print(coef_df)

coef_summary = pd.DataFrame(
    {
        "inner_count": pd.Series(all_inner_feature_counter),
        "outer_count": pd.Series(outer_feature_counter),
        "coef_mean": coef_df.mean(),
        "coef_sd": coef_df.std(),
    }
)

coef_summary = coef_summary.sort_values("outer_count", ascending=False)
coef_summary_short = coef_summary.head(8)

coef_summary_short.to_excel("output/feature_stability_and_coefficients.xlsx", index=True)
print(coef_summary_short)


# %%
# ------------------ Calculate Metrics for the Cross-Validation ------------------

results_df = pd.DataFrame(results)

if not np.isfinite(oof_preds).all():
    raise ValueError("Missing or invalid outer-fold predictions")

mean_auc = results_df["test_auc"].mean()
std_auc = results_df["test_auc"].std()

pooled_auc = roc_auc_score(y, oof_preds)

print(f"Mean outer AUC: {mean_auc:.3f}")
print(f"SD outer AUC: {std_auc:.3f}")
print(f"Pooled OOF AUC: {pooled_auc:.3f}")

# %%
# ------------------ Calculate Bootstrap Confidence Intervals ------------------

boot_iterations = 10000
boot_aucs = []

rng = np.random.RandomState(42)

for _ in range(boot_iterations):

    # Resample labels and held-out predictions together, preserving class counts.
    y_boot, preds_boot = resample(
        y,
        oof_preds,
        replace=True,
        stratify=y,
        random_state=rng,
    )

    # Calculate AUC for bootstrap sample
    boot_auc = roc_auc_score(y_boot, preds_boot)

    boot_aucs.append(boot_auc)

lower = np.percentile(boot_aucs, 2.5)
upper = np.percentile(boot_aucs, 97.5)

print(f"AUC: {pooled_auc:.3f}")
print(f"95% CI: [{lower:.3f}, {upper:.3f}]")






# %%
# ------------------ Create a Correlation Analysis ------------------


# make a corr analysis.
all_selected_features = []
for res_dict in results:
    features = res_dict["selected_features"]
    plt.figure()
    sns.heatmap(
        X[features].corr(method="pearson"), annot=True, fmt=".2f", linewidths=0.8
    )
    plt.show()
    plt.close()
    all_selected_features.extend(features)

print(set(all_selected_features))
# %%

# %%
# ------------------ Create Histogram of Bootstrap AUCs ------------------

# The interval is conditional on the fixed out-of-fold predictions.
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

ax.hist(boot_aucs, bins=30,)

# Add vertical lines for the pooled AUC and the 95% CI
ax.axvline(pooled_auc, color="#142e49", linewidth=2.5,
           label=f"Pooled AUROC = {pooled_auc:.3f}")
ax.axvline(lower, color="#c05a14", linestyle="--", linewidth=2,
           label=f"95% percentile CI = {lower:.3f}–{upper:.3f}")
ax.axvline(upper, color="#c05a14", linestyle="--", linewidth=2)


ax.set_title("Bootstrap distribution of out-of-fold AUROC", fontsize=15)
ax.set_xlabel("AUROC")
ax.set_ylabel("Number of bootstrap samples")
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper left", frameon=False, title=f"{boot_iterations:,} stratified resamples")
for extension in ("png", "svg"):
    fig.savefig(f"fig/AUROC_bootstrap_oof.{extension}", dpi=300)
plt.show()
plt.close(fig)




# %% 
# --------------------- ROC curve for the same pooled outer-fold predictions --------------
fpr, tpr, _ = roc_curve(y, oof_preds)
plt.figure(figsize=(8, 8))
plt.plot(
    fpr,
    tpr,
    linewidth=3,
    label=f"AUC = {pooled_auc:.3f} (95% CI: {lower:.3f}-{upper:.3f})",
)
plt.plot([0, 1], [0, 1], "--", linewidth=2, alpha=0.6, color="orange")

plt.xlabel("False Positive Rate (1- Specificity)", fontsize=12)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=12)
plt.title("ROC Curve – BA vs CO", fontsize=16)
plt.legend(fontsize=13, loc="lower right")

plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig/ROC_nested_pooled.png", dpi=300)
plt.savefig("fig/ROC_nested_pooled.svg")
plt.show()


# %%


def compute_operating_points(
    y_true, y_prob, target_sensitivity=None, target_specificity=None
):
    """Return best threshold satisfying sensitivity or specificity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, drop_intermediate=False)

    # REMOVE THE FIRST POINT (threshold = inf)
    fpr = fpr[1:]
    tpr = tpr[1:]
    thresholds = thresholds[1:]

    # Sensitivity / specificity arrays
    sensitivity = tpr  # remove threshold (inf)
    specificity = 1 - fpr  # remove threshold (inf)

    thres_df = pd.DataFrame(
        {
            "thresholds": thresholds,
            "sensitivity": sensitivity,
            "specificity": specificity,
        }
    )

    pprint(thres_df)

    def metrics_at_threshold(th):
        y_pred = (y_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
        acc = (tp + tn) / (tp + tn + fp + fn)

        # from lit
        prevalence = 1 / 15000
        a_ppv = (sens * prevalence) / (
            (sens * prevalence) + (1 - spec) * (1 - prevalence)
        )
        a_npv = (spec * (1 - prevalence)) / (
            ((1 - sens) * prevalence) + spec * (1 - prevalence)
        )

        return {
            "threshold": th,
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
            "accuracy": acc,
            "adjusted_ppv": a_ppv if a_ppv > 0.0005 else "< 0.05%",
            "adjusted_npv": a_npv,
        }

    # Find threshold for Sensitivity ≥ X
    results = []
    if target_sensitivity is not None:
        idx = np.where(sensitivity >= target_sensitivity)[0]
        if len(idx) > 0:
            th = thresholds[idx[0]]
            results.append(
                {
                    "operating_point": f"Sensitivity ≥ {target_sensitivity}",
                    **metrics_at_threshold(th),
                }
            )

    # Find threshold for Specificity ≥ X
    if target_specificity is not None:
        idx = np.where(specificity >= target_specificity)[0]

        if len(idx) > 0:
            th = thresholds[idx[-1]]
            results.append(
                {
                    "operating_point": f"Specificity ≥ {target_specificity}",
                    **metrics_at_threshold(th),
                }
            )

    return pd.DataFrame(results)


# Exploratory points on the pooled ROC curve, without independent cutoff validation.

ops = pd.concat(
    [
        compute_operating_points(
            y,
            oof_preds,
            target_sensitivity=0.975,
        ),
        compute_operating_points(
            y,
            oof_preds,
            target_sensitivity=0.950,
        ),
        compute_operating_points(
            y,
            oof_preds,
            target_specificity=0.95,
        ),
    ]
)

print(ops)
ops.to_excel("output/exploratory_operating_points.xlsx", index=False)


# %%
