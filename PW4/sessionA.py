"""PW4 Session A - concrete compressive strength (supervised learning).

Input : data/concrete.csv   (written by fetch_concrete.py)
Output: results/A_metrics.csv (+ other tables in results/, figures in figures/)
"""
import os

import matplotlib
matplotlib.use("Agg")                         # write PNG files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

# ---- choices justified in the README -------------------------------------
CHOSEN_K = 9            # KNN neighbours (A6)
CHOSEN_DEPTH = 5        # decision-tree max_depth (A6)
CHOSEN_T = 0.9          # decision threshold for "reaches 40 MPa" (A7)
SEED = 42

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def _fmt(table):
    """Floats with 3 decimals, integers unchanged (for the markdown printout)."""
    return table.map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)


def save(table, name):
    """Save a table as CSV and print it as markdown (copied into the README)."""
    table.to_csv(f"results/{name}.csv", index=False)
    print(f"\n### {name}\n{_fmt(table).to_markdown(index=False)}\n")


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else np.nan


# ---- A1. Load ------------------------------------------------------------
df = pd.read_csv("data/concrete.csv")
print("Loaded:", df.shape)

# ---- A2. Clean and look --------------------------------------------------
n_dup = df.duplicated().sum()
print("Duplicate rows:", n_dup)
print("Missing values per column:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("After removing duplicates:", df.shape)
X = df.drop(columns="strength")
y = df["strength"]
print(df.describe().round(2).to_markdown())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(df["cement"], df["strength"], s=8, alpha=0.5)
axes[0].set(xlabel="cement (kg/m³)", ylabel="strength (MPa)", title="Strength vs cement")
axes[1].scatter(df["age"], df["strength"], s=8, alpha=0.5)
axes[1].set_xscale("log")
axes[1].set(xlabel="age (days, log scale)", ylabel="strength (MPa)", title="Strength vs age")
fig.tight_layout(); fig.savefig("figures/A2_strength_vs_cement_age.png", dpi=150); plt.close(fig)

# ---- A3. Split -----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED)
print("Train:", X_train.shape, " Test:", X_test.shape)
n_train = len(X_train)

# ---- A4. Linear regression -----------------------------------------------
lin = LinearRegression().fit(X_train, y_train)
print("Intercept:", round(lin.intercept_, 3))
print(pd.Series(lin.coef_, index=X.columns).round(4))
pred_tr, pred_te = lin.predict(X_train), lin.predict(X_test)
r2_tr = r2_score(y_train, pred_tr)
lin_table = pd.DataFrame([{
    "train RMSE": rmse(y_train, pred_tr), "test RMSE": rmse(y_test, pred_te),
    "test MAE": mean_absolute_error(y_test, pred_te), "train R2": r2_tr,
    "train adj R2": adj_r2(r2_tr, n_train, X.shape[1]),
    "test R2": r2_score(y_test, pred_te)}])
save(lin_table, "A4_linear")

resid = y_test - pred_te
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(X_test["age"], resid, s=12, alpha=0.6)
ax.axhline(0, color="k", lw=1)
ax.set_xscale("log")
ax.set(xlabel="age (days, log scale)", ylabel="residual: true − predicted (MPa)",
       title="Linear regression: test residuals vs age")
fig.tight_layout(); fig.savefig("figures/A4_residuals_vs_age.png", dpi=150); plt.close(fig)
print("Mean test residual by age group:")
print(resid.groupby(pd.cut(X_test["age"], [0, 7, 28, 90, 400])).agg(["mean", "count"]).round(2))

# ---- A5. Polynomial regression -------------------------------------------
rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(), LinearRegression())
    poly.fit(X_train, y_train)
    p = poly[0].n_output_features_
    ptr, pte = poly.predict(X_train), poly.predict(X_test)
    r2tr = r2_score(y_train, ptr)
    rows.append({"degree": d, "p": p, "train RMSE": rmse(y_train, ptr),
                 "test RMSE": rmse(y_test, pte), "train R2": r2tr,
                 "train adj R2": adj_r2(r2tr, n_train, p),
                 "test R2": r2_score(y_test, pte)})
poly_table = pd.DataFrame(rows)
save(poly_table, "A5_polynomial")

# ---- A6. Classification --------------------------------------------------
y_class = (df["strength"] >= 40).astype(int)      # 1 = reaches 40 MPa
print("Class proportions:\n", y_class.value_counts(normalize=True).round(3))
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=SEED, stratify=y_class)

# KNN sweep
rows = []
for K in [1, 3, 5, 7, 15, 25, 51, 101]:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    knn.fit(Xc_train, c_train)
    rows.append({"K": K, "train acc": knn.score(Xc_train, c_train),
                 "test acc": knn.score(Xc_test, c_test)})
knn_table = pd.DataFrame(rows)
save(knn_table, "A6_knn_sweep")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(knn_table["K"], knn_table["train acc"], "o-", label="train")
ax.plot(knn_table["K"], knn_table["test acc"], "s-", label="test")
ax.axvline(CHOSEN_K, color="grey", ls=":", label=f"chosen K = {CHOSEN_K}")
ax.set_xscale("log"); ax.set(xlabel="K (log scale)", ylabel="accuracy", title="KNN: accuracy vs K")
ax.legend(); fig.tight_layout(); fig.savefig("figures/A6_knn_sweep.png", dpi=150); plt.close(fig)

# with vs without scaler at chosen K
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=CHOSEN_K))
knn_raw = KNeighborsClassifier(n_neighbors=CHOSEN_K)
scaler_table = pd.DataFrame([
    {"model": f"KNN K={CHOSEN_K} with StandardScaler",
     "test acc": knn_scaled.fit(Xc_train, c_train).score(Xc_test, c_test)},
    {"model": f"KNN K={CHOSEN_K} without scaler",
     "test acc": knn_raw.fit(Xc_train, c_train).score(Xc_test, c_test)}])
save(scaler_table, "A6_knn_scaler")

# robustness over five splits (KNN with/without scaler and chosen tree)
rows = []
for rs in range(5):
    a, b, ca, cb = train_test_split(X, y_class, test_size=0.2,
                                    random_state=rs, stratify=y_class)
    rows.append({
        "random_state": rs,
        "KNN scaled": make_pipeline(StandardScaler(), KNeighborsClassifier(CHOSEN_K)).fit(a, ca).score(b, cb),
        "KNN unscaled": KNeighborsClassifier(CHOSEN_K).fit(a, ca).score(b, cb),
        f"tree depth={CHOSEN_DEPTH}": DecisionTreeClassifier(criterion="entropy", max_depth=CHOSEN_DEPTH,
                                       random_state=0).fit(a, ca).score(b, cb),
        "tree unlimited": DecisionTreeClassifier(criterion="entropy", max_depth=None,
                                                 random_state=0).fit(a, ca).score(b, cb)})
splits = pd.DataFrame(rows)
summary = pd.DataFrame([{"random_state": "mean", **splits.iloc[:, 1:].mean().to_dict()},
                        {"random_state": "std", **splits.iloc[:, 1:].std().to_dict()}])
splits = pd.concat([splits.astype({"random_state": str}), summary], ignore_index=True)
save(splits, "A6_five_splits")

# Decision-tree sweep
rows = []
for depth in [1, 2, 3, 4, 5, 6, 8, None]:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=depth,
                               min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
    rows.append({"max_depth": str(depth), "actual depth": t.get_depth(),
                 "leaves": t.get_n_leaves(), "train acc": t.score(Xc_train, c_train),
                 "test acc": t.score(Xc_test, c_test)})
tree_table = pd.DataFrame(rows)
save(tree_table, "A6_tree_sweep")
fig, ax = plt.subplots(figsize=(6, 4))
xs = range(len(tree_table))
ax.plot(xs, tree_table["train acc"], "o-", label="train")
ax.plot(xs, tree_table["test acc"], "s-", label="test")
ax.set_xticks(list(xs)); ax.set_xticklabels(tree_table["max_depth"])
ax.set(xlabel="max_depth", ylabel="accuracy", title="Decision tree: accuracy vs depth")
ax.legend(); fig.tight_layout(); fig.savefig("figures/A6_tree_sweep.png", dpi=150); plt.close(fig)

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=CHOSEN_K)).fit(Xc_train, c_train)
tree = DecisionTreeClassifier(criterion="entropy", max_depth=CHOSEN_DEPTH,
                              random_state=0).fit(Xc_train, c_train)
print("Top two levels of the chosen tree:")
print(export_text(tree, feature_names=list(X.columns), max_depth=2))


# ---- A7. Metrics ---------------------------------------------------------
def metrics_row(name, y_true, y_pred, threshold):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"model": name, "threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred)}


rows = [metrics_row(f"KNN (K={CHOSEN_K}, scaled)", c_test, knn.predict(Xc_test), 0.5),
        metrics_row(f"Tree (entropy, depth={CHOSEN_DEPTH})", c_test, tree.predict(Xc_test), 0.5)]
save(pd.DataFrame(rows), "A7_models")

proba = knn.predict_proba(Xc_test)[:, 1]
th_rows = [metrics_row(f"KNN K={CHOSEN_K}", c_test, (proba >= t).astype(int), t)
           for t in [0.3, 0.5, 0.7, 0.9]]
th_table = pd.DataFrame(th_rows)
save(th_table, "A7_thresholds")

final = pd.DataFrame(rows + [metrics_row(f"KNN (K={CHOSEN_K}, scaled)", c_test,
                                         (proba >= CHOSEN_T).astype(int), CHOSEN_T)])
final.to_csv("results/A_metrics.csv", index=False)      # used by Snakemake (B7)

# ---- A8. Feature importance ----------------------------------------------
std_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
perm_knn = permutation_importance(knn, Xc_test, c_test, scoring="f1",
                                  n_repeats=20, random_state=0)
perm_tree = permutation_importance(tree, Xc_test, c_test, scoring="f1",
                                   n_repeats=20, random_state=0)
imp = pd.DataFrame({
    "feature": X.columns,
    "raw coef (MPa per unit)": lin.coef_,
    "std coef (MPa per SD)": std_lin[-1].coef_,
    "tree importance": tree.feature_importances_,
    "perm KNN (ΔF1)": perm_knn.importances_mean,
    "perm KNN std": perm_knn.importances_std,
    "perm tree (ΔF1)": perm_tree.importances_mean,
    "perm tree std": perm_tree.importances_std,
})
save(imp, "A8_importance")
ranks = pd.DataFrame({"feature": X.columns,
                      "rank |raw coef|": imp["raw coef (MPa per unit)"].abs().rank(ascending=False).astype(int),
                      "rank |std coef|": imp["std coef (MPa per SD)"].abs().rank(ascending=False).astype(int),
                      "rank tree": imp["tree importance"].rank(ascending=False).astype(int),
                      "rank perm KNN": imp["perm KNN (ΔF1)"].rank(ascending=False).astype(int),
                      "rank perm tree": imp["perm tree (ΔF1)"].rank(ascending=False).astype(int)})
save(ranks, "A8_ranks")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].barh(X.columns, imp["std coef (MPa per SD)"]); axes[0].set_title("Standardised coefficients (MPa / SD)")
axes[1].barh(X.columns, imp["tree importance"]); axes[1].set_title("Tree feature_importances_")
axes[2].barh(X.columns, imp["perm KNN (ΔF1)"], xerr=imp["perm KNN std"]); axes[2].set_title("Permutation importance, KNN (drop in F1)")
for a in axes:
    a.axvline(0, color="k", lw=0.8); a.invert_yaxis()
fig.tight_layout(); fig.savefig("figures/A8_importance.png", dpi=150); plt.close(fig)

# ---- Bonus: physics-chosen features --------------------------------------
def phys(X_, wb):
    out = X_.copy()
    out["log_age"] = np.log(out.pop("age"))
    if wb:
        out["w_b"] = out.pop("water") / (out["cement"] + out["slag"] + out["ash"])
    return out

rows = []
for name, wb in [("linear, log(age)", False), ("linear, log(age) + w/b instead of water", True)]:
    m = LinearRegression().fit(phys(X_train, wb), y_train)
    rows.append({"model": name, "p": phys(X_train, wb).shape[1],
                 "test RMSE": rmse(y_test, m.predict(phys(X_test, wb))),
                 "test R2": r2_score(y_test, m.predict(phys(X_test, wb)))})
save(pd.DataFrame(rows), "A_bonus_physics")
print("Session A done.")
