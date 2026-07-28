# %% ------------------ IMPORTS ------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# import fancy feature selector
from feature_engine.selection import MRMR


from pprint import pprint
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn import set_config
from sklearn.metrics import roc_curve, roc_auc_score, auc, confusion_matrix
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.utils import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

# import custom data import
from data_import import load_metabolomics

# load the data
df, feature_cols, meta_cols, limit_df, class_mapping = load_metabolomics(
    "data/data.xlsx",
    missing_threshold=0.5,
    censoring=False,
    include_amino=True,
)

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

clf_pipe = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        ("scale", StandardScaler()),  # z-score normalisation
        # ("abs", FunctionTransformer(lambda x: np.abs(x))),
        # ("sfs", sfs),
        # ("kbest", kbest),
        ("mrmr", mrmr),
        ("model", lr),
    ]
)
# %%
df = df[df["Sample Type"].isin(["BA-B", "CO-B"])]

y = df["Sample Type"].map({"BA-B": 1, "CO-B": 0})
X = df[feature_cols]
# X, _, y, _ = train_test_split(df[feature_cols], y, test_size=0.2, random_state=42)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

results = []  # list of dicts, one per fold
oof_preds = np.zeros(len(X))

fold = 1
for train_idx, test_idx in skf.split(X, y):

    # Fit pipeline
    clf_pipe.fit(X.iloc[train_idx], y.iloc[train_idx])

    # Predict on test fold
    y_preds = clf_pipe.predict_proba(X.iloc[test_idx])[:, 1]
    oof_preds[test_idx] = y_preds

    # Compute fold AUC
    fold_auc = roc_auc_score(y.iloc[test_idx], y_preds)

    #  Extract selected features
    # mask = clf_pipe.named_steps["kbest"].get_support()
    # mask = clf_pipe.named_steps["sfs"].get_support()
    mask = clf_pipe.named_steps["mrmr"].get_support()
    selected_features = X.columns[mask].tolist()

    # ---- Extract coefficients (only k features) ----

    # coef = clf_pipe.named_steps["model"].coef_.ravel()  # length = k
    # coef_dict = dict(zip(selected_features, coef))

    # ---- Save fold info ----
    results.append(
        {
            "fold": fold,
            "test_auc": fold_auc,
            "selected_features": selected_features,
            # "coefficients": coef_dict,
            "test_index": test_idx,  # index of test samples
            "test_preds": y_preds.tolist(),  # predictions
        }
    )

    print(f"Fold {fold} AUC: {fold_auc:.3f}")
    print("Selected features:", selected_features)
    # print("Coefficients:")
    # pprint(coef_dict)
    print("-" * 50)

    fold += 1

# Convert results to DataFrame (features + coefs become str)
results_df = pd.DataFrame(results)


fpr, tpr, th = roc_curve(y, oof_preds)
AUC = auc(fpr, tpr)

print("CV AUC:", AUC)

# %%

# make a corr analysis.
all_selected_features = []
for res_dict in results:
    features = res_dict["selected_features"]
    sns.heatmap(
        X[features].corr(method="pearson"), annot=True, fmt=".2f", linewidths=0.8
    )
    plt.show()
    all_selected_features.extend(features)

print(set(all_selected_features))
# %%

from collections import Counter

counts = Counter(all_selected_features)
n_folds = len(results)

stability = pd.DataFrame.from_dict(counts, orient="index", columns=["count"]).assign(
    freq=lambda df: df["count"] / n_folds
)
stability_sorted = stability.sort_values("freq", ascending=False)
print(stability_sorted)
# %%

final_features = (stability_sorted.head(5).index).to_list()

print(final_features)
# %%

final_pipe = Pipeline(
    [
        ("impute", SimpleImputer(strategy="median")),
        ("log2", FunctionTransformer(lambda x: np.log2(x + 1))),
        ("scale", StandardScaler()),  # z-score normalisation
        # ("abs", FunctionTransformer(lambda x: np.abs(x))),
        ("model", LogisticRegression()),
    ]
)

X_reduced = df[final_features]

skf_final = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


final_results = []  # list of dicts, one per fold
final_oof_preds = np.zeros(len(X))

fold = 1
for train_idx, test_idx in skf_final.split(X_reduced, y):

    # Fit pipeline
    final_pipe.fit(X_reduced.iloc[train_idx], y.iloc[train_idx])

    # Predict on test fold
    y_preds = final_pipe.predict_proba(X_reduced.iloc[test_idx])[:, 1]
    oof_preds[test_idx] = y_preds

    # Compute fold AUC
    fold_auc = roc_auc_score(y.iloc[test_idx], y_preds)

    #  Extract coefficients for final features
    coef = final_pipe.named_steps["model"].coef_.ravel()  # length = k
    intercept = final_pipe.named_steps["model"].intercept_[0]

    coef_dict = dict(zip(final_features, coef))

    # ---- Save fold info ----
    final_results.append(
        {
            "fold": fold,
            "test_auc": fold_auc,
            "coefficients": coef_dict,
            "test_index": test_idx,  # index of test samples
            "test_preds": y_preds.tolist(),  # predictions
            "intercept": intercept,
        }
    )

    print(f"Fold {fold} AUC: {fold_auc:.3f}")
    print("Coefficients:")
    pprint(coef_dict)
    print("-" * 50)

    fold += 1

fpr, tpr, th = roc_curve(y, oof_preds)
plt.plot(fpr, tpr)
AUC = auc(fpr, tpr)

print("5-fold CV AUC:", AUC)


# %% create a final mean model
coef_df = pd.DataFrame([res["coefficients"] for res in final_results])
intercepts = pd.Series([res["intercept"] for res in final_results])

# %%

coef_mean = coef_df.mean(axis=0)
coef_std = coef_df.std(axis=0)

intercept_mean = intercepts.mean()
intercept_std = intercepts.std()

coef_table = pd.DataFrame(
    {
        "Feature": coef_mean.index,
        "Coefficient_Mean": coef_mean.values,
        "Coefficient_SD": coef_std.values,
    }
)

# Add intercept at bottom
coef_table = pd.concat(
    [
        coef_table,
        pd.DataFrame(
            {
                "Feature": ["Intercept"],
                "Coefficient_Mean": [intercept_mean],
                "Coefficient_SD": [intercept_std],
            }
        ),
    ],
    ignore_index=True,
)

coef_table.to_excel("output/final_model_coefficients.xlsx", index=False)


final_lr = LogisticRegression()
final_lr.coef_ = coef_mean.values.reshape(1, -1)
final_lr.intercept_ = np.array([intercept_mean])
final_lr.classes_ = np.array([0, 1])
final_lr.feature_names_in_ = np.array(final_features)

final_pipe.named_steps["lr"] = final_lr

y_pred_proba_final = final_pipe.predict_proba(X_reduced)[:, 1]
y_pred_final = final_pipe.predict(X_reduced)


fpr, tpr, th = roc_curve(y, y_pred_proba_final)
final_AUC = auc(fpr, tpr)

print("Averaged-model AUC:", final_AUC)
# %% bootstrap CI
from sklearn.utils import resample

boot_aucs = []
boot_iterations = 10000

for _ in range(boot_iterations):
    idx = resample(np.arange(len(y)), replace=True)
    boot_aucs.append(
        roc_auc_score(y.iloc[idx], final_pipe.predict_proba(X_reduced.iloc[idx])[:, 1]),
    )

lower = np.percentile(boot_aucs, 2.5)
upper = np.percentile(boot_aucs, 97.5)

print(f"95% CI: [{lower:.3f}, {upper:.3f}]")

plt.hist(boot_aucs, bins=30)
plt.show()
# %%
plt.figure(figsize=(8, 8))
plt.plot(
    fpr,
    tpr,
    linewidth=3,
    label=f"AUC = {final_AUC:.3f} (95% CI: {lower:.3f}-{upper:.3f})",
)
plt.plot([0, 1], [0, 1], "k--", linewidth=2, alpha=0.6, color="orange")

plt.xlabel("False Positive Rate (1- Specificity)", fontsize=12)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=12)
plt.title("ROC Curve – BA vs CO", fontsize=16)
plt.legend(fontsize=13, loc="lower right")

plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig/ROC_final_model.png", dpi=300)
plt.savefig("fig/ROC_final_model.svg")
plt.show()


# %%


def compute_operating_points(
    y_true, y_prob, target_sensitivity=None, target_specificity=None
):
    """Return best threshold satisfying sensitivity or specificity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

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


# ---- Calculate table for your final model ----

ops = pd.concat(
    [
        compute_operating_points(
            y,
            y_pred_proba_final,
            target_sensitivity=0.975,
        ),
        compute_operating_points(
            y,
            y_pred_proba_final,
            target_sensitivity=0.950,
        ),
        compute_operating_points(
            y,
            y_pred_proba_final,
            target_specificity=0.95,
        ),
    ]
)

print(ops)
ops.to_excel("output/final_operating_points.xlsx", index=False)


# %%
