"""PW4 Session B - wine chemistry (unsupervised learning): PCA and K-Means.

Input : the UCI Wine data shipped with scikit-learn (Forina et al.)
Output: results/B_agreement.csv (+ other tables in results/, figures in figures/)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHOSEN_KCLUST = 3        # number of clusters (B4, justified in README)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def _fmt(table):
    """Floats with 3 decimals, integers unchanged (for the markdown printout)."""
    return table.map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)


def save(table, name, index=False):
    table.to_csv(f"results/{name}.csv", index=index)
    print(f"\n### {name}\n{_fmt(table).to_markdown(index=index)}\n")


# ---- B1. Load and hide the labels ----------------------------------------
wine = load_wine(as_frame=True)
X = wine.data                      # 178 x 13
cultivar = wine.target             # 0/1/2 -- not used until B6
print(wine.DESCR)
desc = X.describe().T
desc["range"] = desc["max"] - desc["min"]
save(desc.sort_values("std", ascending=False).reset_index(names="measurement")
     [["measurement", "mean", "std", "min", "max", "range"]], "B1_describe")

# ---- B2. PCA on raw data -------------------------------------------------
pca_raw = PCA().fit(X)
print("Raw PCA explained variance ratio:", pca_raw.explained_variance_ratio_.round(4))
load_raw = pd.Series(pca_raw.components_[0], index=X.columns)
save(load_raw.reindex(load_raw.abs().sort_values(ascending=False).index)
     .rename("PC1 loading (raw)").rename_axis("measurement").reset_index(), "B2_raw_PC1_loadings")

# ---- B3. Scale, then PCA again -------------------------------------------
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("Z means (should be 0):", Z.mean(axis=0).round(10))
print("Z stds  (should be 1):", Z.std(axis=0).round(10))
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
save(pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(evr))],
                   "explained variance ratio": evr, "cumulative": cum}), "B3_scree")
n90 = int(np.argmax(cum >= 0.9) + 1)
print(f"Components for 90 %: {n90};  PC1+PC2 keep {cum[1]:.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
idx = np.arange(1, len(evr) + 1)
ax.bar(idx, evr, label="per component")
ax.plot(idx, cum, "o-", color="C1", label="cumulative")
ax.axhline(0.9, color="red", ls="--", label="90 %")
ax.set_xticks(idx); ax.set(xlabel="principal component", ylabel="explained variance ratio",
                           title="Scree plot (scaled wine data)")
ax.legend(); fig.tight_layout(); fig.savefig("figures/B3_scree.png", dpi=150); plt.close(fig)

loads = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
for pc in ["PC1", "PC2"]:
    save(loads[pc].sort_values(ascending=False).rename_axis("measurement").reset_index(),
         f"B3_{pc}_loadings")

scores = pca.transform(Z)
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=15, color="C0")
ax.set(xlabel=f"PC1 ({evr[0]:.1%})", ylabel=f"PC2 ({evr[1]:.1%})", title="Wines on PC1–PC2 (no labels)")
fig.tight_layout(); fig.savefig("figures/B3_pc_scatter.png", dpi=150); plt.close(fig)

# ---- B4. K-Means ---------------------------------------------------------
rows = []
for rs in range(8):
    km1 = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs).fit(Z)
    rows.append({"random_state": rs, "inertia (n_init=1)": km1.inertia_, "n_iter_": km1.n_iter_})
save(pd.DataFrame(rows), "B4a_inertia_seeds")

rows = []
for k in range(1, 11):
    rows.append({"k": k, "inertia": KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z).inertia_})
elbow = pd.DataFrame(rows)
elbow["drop from k-1"] = -elbow["inertia"].diff()
save(elbow, "B4b_elbow")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(elbow["k"], elbow["inertia"], "o-")
ax.axvline(CHOSEN_KCLUST, color="grey", ls=":", label=f"chosen k = {CHOSEN_KCLUST}")
ax.set_xticks(range(1, 11)); ax.set(xlabel="k", ylabel="inertia", title="K-Means elbow (scaled data)")
ax.legend(); fig.tight_layout(); fig.savefig("figures/B4_elbow.png", dpi=150); plt.close(fig)

km = KMeans(n_clusters=CHOSEN_KCLUST, init="k-means++", n_init=10,
            max_iter=300, random_state=0).fit(Z)

# ---- B5. What are the clusters? ------------------------------------------
print("Cluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
centres.insert(0, "size", np.bincount(km.labels_))
centres.index.name = "cluster"
save(centres.T.reset_index(names="measurement"), "B5_centres")
centres_z = pd.DataFrame(km.cluster_centers_, columns=X.columns)
save(centres_z.T.reset_index(names="measurement"), "B5_centres_scaled")

fig, ax = plt.subplots(figsize=(6, 5))
sc = ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", s=15)
ax.legend(*sc.legend_elements(), title="cluster")
ax.set(xlabel=f"PC1 ({evr[0]:.1%})", ylabel=f"PC2 ({evr[1]:.1%})", title="Wines on PC1–PC2, coloured by K-Means cluster")
fig.tight_layout(); fig.savefig("figures/B5_pc_scatter_clusters.png", dpi=150); plt.close(fig)

# ---- B6. The reveal ------------------------------------------------------
versions = {
    "(i) scaled, 13 measurements": Z,
    "(ii) raw, unscaled": X.values,
    "(iii) first 2 PCs of scaled data": scores[:, :2],
}
rows = []
for name, data in versions.items():
    labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(data)
    table = pd.crosstab(cultivar, labels, rownames=["cultivar"], colnames=["cluster"])
    print(f"\nCrosstab {name}:\n{table.to_markdown()}")
    rows.append({"K-Means version (k=3)": name,
                 "agreement": table.max(axis=0).sum() / len(cultivar)})
agreement = pd.DataFrame(rows)
save(agreement, "B6_agreement")
agreement.to_csv("results/B_agreement.csv", index=False)      # used by Snakemake (B7)

# ---- Bonus: what do labels buy you? --------------------------------------
Xtr, Xte, ytr, yte = train_test_split(X, cultivar, test_size=0.25,
                                      random_state=42, stratify=cultivar)
rows = []
for name, model in [("Scaler + KNN(5), 13 measurements",
                     make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
                    ("Scaler + PCA(2) + KNN(5)",
                     make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)))]:
    rows.append({"supervised model": name, "test accuracy": model.fit(Xtr, ytr).score(Xte, yte)})
save(pd.DataFrame(rows), "B_bonus_supervised")
print("Session B done.")
