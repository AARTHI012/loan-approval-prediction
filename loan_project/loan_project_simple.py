"""
Loan Approval Prediction - Statlog German Credit (OpenML 'credit-g', from UCI)
Run:  pip install scikit-learn pandas matplotlib seaborn
      python loan_project_pipeline.py
Outputs: results/*.csv + results/all_tables.txt (every table, template order)
         figures/*.png (named by figure number in the report template)
"""
import os, sys, time, platform, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, log_loss, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
                             average_precision_score, classification_report)
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
T0 = time.perf_counter()
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
open("results/all_tables.txt", "w").close()


def show(df, name, title):
    """Print a table, save it as CSV and append to all_tables.txt."""
    txt = f"\n=== {title}  [{name}.csv] ===\n{df.to_string(index=False)}\n"
    print(txt)
    df.to_csv(f"results/{name}.csv", index=False)
    with open("results/all_tables.txt", "a") as f:
        f.write(txt)


def kv(pairs):
    return pd.DataFrame(pairs, columns=["Item", "Details"])


def savefig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=200)
    plt.close()


def flow(steps, name):
    fig, ax = plt.subplots(figsize=(11, 2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(steps)
    for i, s in enumerate(steps):
        x = (i + 0.5) / n
        ax.text(x, 0.5, s, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.5", fc="#dbeafe", ec="#1e3a8a"))
        if i < n - 1:
            ax.annotate("", xy=((i + 1) / n + 0.01, 0.5), xytext=(x + 0.5 / n - 0.045, 0.5),
                        arrowprops=dict(arrowstyle="->"))
    savefig(name)


# ------------------------------------------------------------------ 6.1 environment
env = kv([
    ("Platform", "Local PC / Colab (write which one you used)"),
    ("CPU", platform.processor() or platform.machine()),
    ("CPU cores", os.cpu_count()),
    ("RAM / GPU", "Fill manually (GPU not used)"),
    ("Operating system", f"{platform.system()} {platform.release()}"),
    ("Python version", sys.version.split()[0]),
    ("Libraries", f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, "
                  f"matplotlib {matplotlib.__version__}, seaborn {sns.__version__}"),
    ("Random seed", SEED)])
show(env, "table_6_1_environment", "Table 6.1 Hardware and Software Environment")

# ------------------------------------------------------------------ 3. dataset
data = fetch_openml("credit-g", version=1, as_frame=True)
df = data.frame.copy()
raw_path = "results/german_credit_raw.csv"
df.to_csv(raw_path, index=False)
print("Date of access:", date.today())
with open("results/run_info.txt", "w") as f:
    f.write(f"Date of access: {date.today().isoformat()}\n")

y = (df["class"].astype(str) == "good").astype(int)      # 1 = good credit -> approve
X = df.drop(columns="class")
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

n_good, n_bad = int(y.sum()), int((y == 0).sum())
miss = df.isna().sum()
show(kv([
    ("Number of instances", len(df)),
    ("Number of input features", X.shape[1]),
    ("Classes", f"good=1 ({n_good}), bad=0 ({n_bad})"),
    ("Data types", f"{len(num_cols)} numeric, {len(cat_cols)} categorical"),
    ("Missing values", f"{int(miss.sum())} total ({miss.sum() / df.size * 100:.2f}%)"),
    ("Duplicate records", int(df.duplicated().sum())),
    ("Class distribution", f"good {n_good / len(df) * 100:.1f}%, bad {n_bad / len(df) * 100:.1f}%"),
    ("File format and size", f"CSV, {os.path.getsize(raw_path) / 1024:.1f} KB"),
    ("Time span", "Not temporal (collected c. 1994)")]),
    "table_3_3_dataset_summary", "Table 3.3 Dataset Summary")

dd = []
for i, c in enumerate(X.columns, 1):
    if c in num_cols:
        rng = f"{X[c].min():g} to {X[c].max():g}"
    else:
        cats = list(X[c].astype(str).unique())
        rng = ", ".join(cats[:6]) + (" ..." if len(cats) > 6 else "")
    dd.append({"S.No": i, "Feature": c, "Type": "numeric" if c in num_cols else "categorical",
               "Range / categories": rng, "Role": "Input"})
dd.append({"S.No": len(dd) + 1, "Feature": "class", "Type": "binary",
           "Range / categories": "good / bad", "Role": "Target"})
show(pd.DataFrame(dd), "table_3_4_data_dictionary", "Table 3.4 Data Dictionary (write descriptions yourself)")

# outliers (IQR rule)
rows = []
for c in num_cols:
    q1, q3 = X[c].quantile([.25, .75]); iqr = q3 - q1
    n_out = int(((X[c] < q1 - 1.5 * iqr) | (X[c] > q3 + 1.5 * iqr)).sum())
    rows.append({"Feature": c, "IQR outliers": n_out, "% of rows": round(n_out / len(X) * 100, 1)})
show(pd.DataFrame(rows), "table_3_6_outliers", "Section 3.6 Outliers (IQR rule)")

# ------------------------------------------------------------------ 3.5 EDA figures
plt.figure(figsize=(4.5, 3.5))
ax = sns.countplot(x=y)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Bad (0)", "Good (1)"])
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
plt.title("Class distribution"); plt.xlabel("Credit risk"); plt.ylabel("Applicants")
savefig("fig_3_1_class_distribution")

plt.figure(figsize=(6.5, 5))
sns.heatmap(X[num_cols].assign(target=y).corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
savefig("fig_3_2_correlation_heatmap")

X[num_cols].hist(figsize=(10, 6), bins=20)
savefig("fig_3_3_histograms")

X[num_cols].plot(kind="box", subplots=True, layout=(2, 4), figsize=(11, 6), sharex=False, sharey=False)
savefig("fig_3_4_boxplots")

plt.figure(figsize=(7.5, 4))
sns.countplot(data=df, x="checking_status", hue="class")
plt.xticks(rotation=20); plt.title("Checking account status vs credit outcome")
savefig("fig_3_5_checking_status_vs_class")

# ------------------------------------------------------------------ 4.3 split BEFORE any fitting
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp,
                                                  random_state=SEED)
show(pd.DataFrame({
    "Subset": ["Training", "Validation", "Test (held out)"], "Ratio (%)": [60, 20, 20],
    "No. of samples": [len(X_train), len(X_val), len(X_test)],
    "Class distribution (good %)": [f"{s.mean() * 100:.1f}" for s in (y_train, y_val, y_test)]}),
    "table_4_2_data_split", "Table 4.2 Data Split (stratified, seed 42, k-fold CV k=5)")


def make_pre(cols):
    n = [c for c in num_cols if c in cols]
    c_ = [c for c in cat_cols if c in cols]
    return ColumnTransformer([("num", StandardScaler(), n),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), c_)])


pre = make_pre(X.columns)
Xt = pre.fit(X_train).transform(X_train)
show(pd.DataFrame([
    {"Step": "Missing values", "Technique": "None needed (0 missing)", "Shape after": f"{X.shape[0]} x {X.shape[1]}"},
    {"Step": "Duplicates", "Technique": "None found", "Shape after": f"{X.shape[0]} x {X.shape[1]}"},
    {"Step": "Outliers", "Technique": "Kept (tree models robust; see table_3_6)", "Shape after": f"{X.shape[0]} x {X.shape[1]}"},
    {"Step": "Encoding", "Technique": "One-hot (train fit only)", "Shape after": f"{Xt.shape[0]} x {Xt.shape[1]} (train)"},
    {"Step": "Scaling", "Technique": "StandardScaler on numeric (train fit only)", "Shape after": f"{Xt.shape[0]} x {Xt.shape[1]} (train)"},
    {"Step": "Class imbalance", "Technique": "class_weight='balanced' (LR, RF)", "Shape after": "unchanged"}]),
    "table_4_1_preprocessing", "Table 4.1 Preprocessing Steps")

flow(["Raw data\n(OpenML credit-g)", "Cleaning\n(0 missing, 0 dup.)", "Stratified split\n60/20/20",
      "One-hot encode\n(train fit)", "Scale numeric\n(train fit)", "Model input"], "fig_4_1_preprocessing_pipeline")
flow(["Dataset", "Preprocessing\npipeline", "Training\n(Baseline, LR, RF, GB)", "Tuning\nGridSearchCV 5-fold",
      "Evaluation\n(test set)", "Interpretation\n& fairness"], "fig_5_1_workflow")

# ------------------------------------------------------------------ 5/6 models
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {
    "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
    "Model 1: Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    "Model 2: Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced",
                                                     random_state=SEED, n_jobs=-1),
}
fitted, fit_time, conv_warn = {}, {}, {}
for name, clf in models.items():
    pipe = Pipeline([("pre", make_pre(X.columns)), ("clf", clf)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.perf_counter(); pipe.fit(X_train, y_train); fit_time[name] = time.perf_counter() - t
    conv_warn[name] = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    fitted[name] = pipe

# hyper-parameter tuning of the proposed model (Gradient Boosting)
grid = {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__max_depth": [2, 3, 4], "clf__subsample": [0.8, 1.0]}
gs = GridSearchCV(Pipeline([("pre", make_pre(X.columns)),
                            ("clf", GradientBoostingClassifier(random_state=SEED))]),
                  grid, cv=cv, scoring="f1", n_jobs=-1)
gs.fit(X_train, y_train)
best = clone(gs.best_estimator_)
t = time.perf_counter(); best.fit(X_train, y_train); fit_time["Proposed: Tuned Gradient Boosting"] = time.perf_counter() - t
fitted["Proposed: Tuned Gradient Boosting"] = best
bp = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
pd.DataFrame({"best_cv_f1": [round(gs.best_score_, 4)]}).to_csv("results/cv_best.csv", index=False)

show(pd.DataFrame([{"Hyperparameter": k.replace("clf__", ""), "Search space": str(v),
                    "Selected value": bp[k.replace("clf__", "")],
                    "Tuning method": "GridSearchCV, 5-fold, scoring=F1"} for k, v in grid.items()]),
     "table_5_3_hyperparameters", f"Table 5.3 Hyperparameters (best CV F1 = {gs.best_score_:.4f})")

# ------------------------------------------------------------------ 6.2 training settings
show(kv([
    ("Loss function", "Log-loss (LR, GB); Gini impurity (RF splits)"),
    ("Optimiser / learning rate", f"LR: lbfgs; GB: stagewise gradient boosting, learning_rate={bp['learning_rate']}"),
    ("Batch size", "Full batch (not applicable)"),
    ("Max epochs / max_iter", f"LR max_iter=1000; GB n_estimators={bp['n_estimators']}"),
    ("Convergence tolerance", "LR tol=1e-4 (default); GB runs all trees (no early stopping)"),
    ("Early stopping", "None; best iteration read from validation curve (Table 6.4)"),
    ("Regularisation", f"LR L2 (C=1); RF max_depth=8; GB max_depth={bp['max_depth']}, subsample={bp['subsample']}"),
    ("Cross-validation folds", "5 (stratified)"),
    ("Total training time", f"{sum(fit_time.values()):.2f} s (final fits) + grid search")]),
    "table_6_2_training_settings", "Table 6.2 Training Settings")

# ------------------------------------------------------------------ 6.3 convergence (tuned GB)
gbm = best["clf"]
Xtr, Xva = best["pre"].transform(X_train), best["pre"].transform(X_val)
tr_loss = [log_loss(y_train, p, labels=[0, 1]) for p in gbm.staged_predict_proba(Xtr)]
va_loss = [log_loss(y_val, p, labels=[0, 1]) for p in gbm.staged_predict_proba(Xva)]
tr_acc = [accuracy_score(y_train, p) for p in gbm.staged_predict(Xtr)]
va_acc = [accuracy_score(y_val, p) for p in gbm.staged_predict(Xva)]
n_it = len(tr_loss)

plt.figure(figsize=(6, 4))
plt.plot(range(1, n_it + 1), tr_loss, label="Training"); plt.plot(range(1, n_it + 1), va_loss, label="Validation")
plt.xlabel("Boosting iteration"); plt.ylabel("Log-loss"); plt.legend(); plt.title("Loss curves")
savefig("fig_6_1_loss_curves")
plt.figure(figsize=(6, 4))
plt.plot(range(1, n_it + 1), tr_acc, label="Training"); plt.plot(range(1, n_it + 1), va_acc, label="Validation")
plt.xlabel("Boosting iteration"); plt.ylabel("Accuracy"); plt.legend(); plt.title("Accuracy curves")
savefig("fig_6_2_metric_curves")

idx = sorted(set([1, max(1, n_it // 10), n_it // 4, n_it // 2, 3 * n_it // 4, n_it]))
show(pd.DataFrame({"Iteration": idx, "Train loss": [round(tr_loss[i - 1], 4) for i in idx],
                   "Val loss": [round(va_loss[i - 1], 4) for i in idx],
                   "Train accuracy": [round(tr_acc[i - 1], 4) for i in idx],
                   "Val accuracy": [round(va_acc[i - 1], 4) for i in idx]}),
     "table_6_3_training_log", "Table 6.3 Training Log")

lr_iter = fitted["Model 1: Logistic Regression"]["clf"].n_iter_
show(kv([
    ("Converged at iteration", f"GB: all {n_it} trees; lowest validation loss at iteration {int(np.argmin(va_loss)) + 1}"),
    ("Final train / validation loss", f"{tr_loss[-1]:.4f} / {va_loss[-1]:.4f}"),
    ("Stopping reason", f"GB: max n_estimators reached; LR: tolerance reached after {int(np.max(lr_iter))} iterations"),
    ("Effect of learning rate", "Not varied here - optional: re-run with learning_rate 0.5 and compare the curve"),
    ("Convergence warnings", f"LR: {conv_warn['Model 1: Logistic Regression']} warning(s); "
                             "numeric features were scaled to help convergence")]),
    "table_6_4_convergence_summary", "Table 6.4 Convergence Summary")

# learning curve + over/underfitting diagnosis
sizes, trs, vas = learning_curve(clone(best), X_train, y_train, cv=cv, scoring="roc_auc",
                                 train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1)
pd.DataFrame({"Training samples": sizes, "Train AUC": trs.mean(1).round(4), "CV AUC": vas.mean(1).round(4)}
             ).to_csv("results/learning_curve.csv", index=False)
plt.figure(figsize=(6, 4))
plt.plot(sizes, trs.mean(1), "o-", label="Training"); plt.plot(sizes, vas.mean(1), "o-", label="CV validation")
plt.xlabel("Training samples"); plt.ylabel("ROC-AUC"); plt.legend(); plt.title("Learning curve (tuned GB)")
savefig("fig_6_3_learning_curve")

rows = []
for name, pipe in fitted.items():
    a = roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1])
    b = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
    diag = "Overfitting" if a - b > 0.10 else ("Underfitting" if b < 0.65 else "Reasonable fit")
    rows.append({"Model": name, "Train AUC": round(a, 4), "Val AUC": round(b, 4),
                 "Gap": round(a - b, 4), "Diagnosis (check yourself)": diag})
show(pd.DataFrame(rows), "table_6_5_overfitting", "Section 6.4 Over/Underfitting (write the Action Taken column yourself)")

# ------------------------------------------------------------------ 7 evaluation
COST_FP, COST_FN = 5, 1          # German Credit cost matrix: approving a bad applicant costs 5x
rows = []
for name, pipe in fitted.items():
    t = time.perf_counter(); pred = pipe.predict(X_test)
    inf_ms = (time.perf_counter() - t) / len(X_test) * 1000
    prob = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    rows.append({"Model": name, "Accuracy": round(accuracy_score(y_test, pred), 4),
                 "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
                 "Recall": round(recall_score(y_test, pred), 4),
                 "F1": round(f1_score(y_test, pred), 4),
                 "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
                 "MCC": round(matthews_corrcoef(y_test, pred), 4),
                 "Cost (5xFP+FN)": COST_FP * fp + COST_FN * fn,
                 "Train time (s)": round(fit_time[name], 3), "Inference (ms/sample)": round(inf_ms, 4)})
res = pd.DataFrame(rows)
show(res, "table_7_3_test_results", "Table 7.3 Performance Comparison (TEST SET)")

key = "Proposed: Tuned Gradient Boosting"
pred_b, prob_b = best.predict(X_test), best.predict_proba(X_test)[:, 1]
print(classification_report(y_test, pred_b, target_names=["bad", "good"]))
_tn, _fp, _fn, _tp = confusion_matrix(y_test, pred_b, labels=[0, 1]).ravel()
pd.DataFrame({"TN": [_tn], "FP": [_fp], "FN": [_fn], "TP": [_tp]}).to_csv("results/confusion_matrix.csv", index=False)

ConfusionMatrixDisplay(confusion_matrix(y_test, pred_b), display_labels=["Bad", "Good"]).plot(cmap="Blues")
plt.title("Confusion matrix - tuned GB (test)")
savefig("fig_7_1_confusion_matrix")

plt.figure(figsize=(5.5, 5))
for name, pipe in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{name.split(':')[-1].strip()} (AUC={roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.legend(fontsize=7); plt.title("ROC curves (test)")
savefig("fig_7_2_roc_curve")

plt.figure(figsize=(5.5, 5))
for name, pipe in fitted.items():
    p_, r_, _ = precision_recall_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    plt.plot(r_, p_, label=f"{name.split(':')[-1].strip()} (AP={average_precision_score(y_test, pipe.predict_proba(X_test)[:, 1]):.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=7); plt.title("Precision-Recall curves (test)")
savefig("fig_7_2b_pr_curve")

# 7.6 error analysis
err = X_test.copy(); err["actual"] = y_test.values; err["predicted"] = pred_b; err["p_good"] = prob_b.round(3)
bad_rows = err[err.actual != err.predicted]
bad_rows.to_csv("results/misclassified_test_samples.csv", index=False)
fp_df = err[(err.actual == 0) & (err.predicted == 1)]; fn_df = err[(err.actual == 1) & (err.predicted == 0)]
ok = err[err.actual == err.predicted]
show(pd.DataFrame([{"Group": n, "Count": len(d), "Mean duration": round(d.duration.mean(), 1),
                    "Mean credit_amount": round(d.credit_amount.mean(), 0), "Mean age": round(d.age.mean(), 1),
                    "Top checking_status": d.checking_status.astype(str).mode().iat[0] if len(d) else "-",
                    "Top purpose": d.purpose.astype(str).mode().iat[0] if len(d) else "-"}
                   for n, d in [("False positives (bad approved)", fp_df), ("False negatives (good rejected)", fn_df),
                                ("Correct predictions", ok)]]),
     "table_7_6_error_analysis", "Section 7.6 Error Analysis (full list in misclassified_test_samples.csv)")

# 7.7 interpretation (permutation importance on raw features)
pi = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)
show(imp.head(10).round(4).rename("AUC drop when shuffled").reset_index().rename(columns={"index": "Feature"}),
     "table_7_7_permutation_importance", "Section 7.7 Top-10 Permutation Importance")
plt.figure(figsize=(7, 4)); imp.head(10)[::-1].plot.barh()
plt.xlabel("Mean drop in ROC-AUC"); plt.title("Permutation importance (tuned GB, test)")
savefig("fig_7_3_feature_importance")

# 7.8 ablation (drop each of the top-5 features and refit)
base_auc = roc_auc_score(y_test, prob_b)
rows = [{"Setting": "All features", "Test F1": round(f1_score(y_test, pred_b), 4), "Test ROC-AUC": round(base_auc, 4)}]
for f in imp.head(5).index:
    cols = [c for c in X.columns if c != f]
    ab = Pipeline([("pre", make_pre(cols)), ("clf", clone(best["clf"]))]).fit(X_train[cols], y_train)
    rows.append({"Setting": f"Without {f}", "Test F1": round(f1_score(y_test, ab.predict(X_test[cols])), 4),
                 "Test ROC-AUC": round(roc_auc_score(y_test, ab.predict_proba(X_test[cols])[:, 1]), 4)})
show(pd.DataFrame(rows), "table_7_8_ablation", "Section 7.8 Ablation Study")

# 8 fairness check on the held-out test set
def group_report(attr, g):
    out = []
    for v in sorted(pd.unique(g)):
        m = (g == v).values; yt, yp = y_test.values[m], pred_b[m]
        out.append({"Attribute": attr, "Group": v, "n": int(m.sum()), "Approval rate": round(yp.mean(), 3),
                    "Accuracy": round((yt == yp).mean(), 3),
                    "TPR (good approved)": round((yp[yt == 1] == 1).mean(), 3) if (yt == 1).any() else np.nan,
                    "FPR (bad approved)": round((yp[yt == 0] == 1).mean(), 3) if (yt == 0).any() else np.nan})
    return out


fair = (group_report("age", pd.Series(np.where(X_test.age.values <= 25, "<=25", ">25")))
        + group_report("personal_status", X_test.personal_status.astype(str).reset_index(drop=True))
        + group_report("foreign_worker", X_test.foreign_worker.astype(str).reset_index(drop=True)))
show(pd.DataFrame(fair), "table_8_fairness", "Chapter 8 Fairness by group (small groups are noisy - say so)")

# 7.9 sample predictions
print("\n=== 7.9 Sample predictions (take a screenshot) ===")
sample_lines = []
for i in range(3):
    p = best.predict_proba(X_test.iloc[[i]])[0, 1]
    line = (f"Applicant {i + 1}: P(good)={p:.2f} -> {'APPROVE' if p >= 0.5 else 'REJECT'} "
            f"(actual: {'good' if y_test.iloc[i] else 'bad'})")
    print(line); sample_lines.append(line)
open("results/sample_predictions.txt", "w").write("\n".join(sample_lines) + "\n")

print(f"\nDone in {time.perf_counter() - T0:.0f} s. See results/all_tables.txt and figures/")
