
import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, Birch, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score, homogeneity_score,
                             completeness_score, v_measure_score)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUT = "lab5_results"
os.makedirs(OUT, exist_ok=True)

path = sys.argv[1] if len(sys.argv) > 1 else "Data_Cortex_Nuclear.xls"
df = pd.read_excel(path)
print("Размер данных:", df.shape)

target_col = "class"
y_text = df[target_col]
protein_cols = [c for c in df.columns if c.endswith("_N")]
print("Число признаков (белков):", len(protein_cols))
print("Классы:\n", y_text.value_counts())

X = df[protein_cols].copy()

miss = X.isna().mean()
print("\nПризнаки с >30% пропусков:", list(miss[miss > 0.3].index))
X = X.loc[:, miss <= 0.3]
X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)

X_scaled = StandardScaler().fit_transform(X)

y_true = LabelEncoder().fit_transform(y_text)
n_classes = len(np.unique(y_true))   # 8 классов

pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
X_2d = pca2.fit_transform(X_scaled)
pca_full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n95 = int(np.searchsorted(cum, 0.95) + 1)
print(f"Компонент PCA для 95% дисперсии: {n95}")
X_pca = PCA(n_components=n95, random_state=RANDOM_STATE).fit_transform(X_scaled)

plt.figure(figsize=(6, 4))
plt.plot(range(1, len(cum) + 1), cum)
plt.axhline(0.95, color="r", ls="--")
plt.xlabel("Число компонент"); plt.ylabel("Накопленная доля дисперсии")
plt.title("PCA: объяснённая дисперсия"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/pca_variance.png", dpi=150); plt.close()

plt.figure(figsize=(7, 5))
sc = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_true, cmap="tab10", s=10)
plt.title("Истинные классы (PCA 2D)")
plt.legend(sc.legend_elements()[0], sorted(y_text.unique()), fontsize=7, loc="best")
plt.tight_layout(); plt.savefig(f"{OUT}/true_classes.png", dpi=150); plt.close()


def internal_metrics(Xd, labels):
    mask = labels != -1
    n_cl = len(set(labels[mask]))
    if n_cl < 2 or mask.sum() < 3:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski=np.nan)
    return dict(silhouette=silhouette_score(Xd[mask], labels[mask]),
                davies_bouldin=davies_bouldin_score(Xd[mask], labels[mask]),
                calinski=calinski_harabasz_score(Xd[mask], labels[mask]))


def external_metrics(labels):
    return dict(ARI=adjusted_rand_score(y_true, labels),
                NMI=normalized_mutual_info_score(y_true, labels),
                homogeneity=homogeneity_score(y_true, labels),
                completeness=completeness_score(y_true, labels),
                v_measure=v_measure_score(y_true, labels))


# 3. Эксперимент 1: выбор k
ks = range(2, 16)
rows = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
    gm = GaussianMixture(n_components=k, random_state=RANDOM_STATE).fit(X_scaled)
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_scaled)
    rows.append(dict(k=k, inertia=km.inertia_,
                     sil_km=silhouette_score(X_scaled, km.labels_),
                     sil_ward=silhouette_score(X_scaled, ag.labels_),
                     bic=gm.bic(X_scaled), aic=gm.aic(X_scaled),
                     ari_km=adjusted_rand_score(y_true, km.labels_)))
sel = pd.DataFrame(rows)
sel.to_csv(f"{OUT}/k_selection.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(sel.k, sel.inertia, "o-"); ax[0].set_title("KMeans: метод локтя"); ax[0].set_xlabel("k")
ax[1].plot(sel.k, sel.sil_km, "o-", label="KMeans")
ax[1].plot(sel.k, sel.sil_ward, "s-", label="Ward")
ax[1].set_title("Silhouette"); ax[1].set_xlabel("k"); ax[1].legend()
ax[2].plot(sel.k, sel.bic, "o-", label="BIC"); ax[2].plot(sel.k, sel.aic, "s-", label="AIC")
ax[2].set_title("GMM: BIC/AIC"); ax[2].set_xlabel("k"); ax[2].legend()
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/k_selection.png", dpi=150); plt.close()
print("\nЛучший k по silhouette (KMeans):", int(sel.loc[sel.sil_km.idxmax(), "k"]))

# 4. Эксперимент 2: DBSCAN
# k-distance график для выбора eps
min_pts = 5
nn = NearestNeighbors(n_neighbors=min_pts).fit(X_scaled)
kd = np.sort(nn.kneighbors(X_scaled)[0][:, -1])
plt.figure(figsize=(6, 4)); plt.plot(kd)
plt.xlabel("Объекты (отсортированы)"); plt.ylabel(f"Расстояние до {min_pts}-го соседа")
plt.title("DBSCAN: k-distance"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/dbscan_kdist.png", dpi=150); plt.close()

db_rows = []
for eps in np.arange(3, 12.5, 0.5):
    for ms in (3, 5, 10, 15):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
        ncl = len(set(lab)) - (1 if -1 in lab else 0)
        r = dict(eps=eps, min_samples=ms, n_clusters=ncl,
                 noise=float((lab == -1).mean()))
        r.update(internal_metrics(X_scaled, lab))
        r["ARI"] = adjusted_rand_score(y_true, lab)
        db_rows.append(r)
db = pd.DataFrame(db_rows)
db.to_csv(f"{OUT}/dbscan_grid.csv", index=False)
db_ok = db[(db.n_clusters >= 2) & (db.noise < 0.5)]
best_db = (db_ok.sort_values("silhouette", ascending=False).iloc[0]
           if len(db_ok) else db.sort_values("ARI", ascending=False).iloc[0])
print("\nЛучшие параметры DBSCAN:\n", best_db)

# 5. Эксперимент 3: Agglomerative linkage
ag_rows = []
for link in ("ward", "complete", "average", "single"):
    lab = AgglomerativeClustering(n_clusters=n_classes, linkage=link).fit_predict(X_scaled)
    r = dict(linkage=link); r.update(internal_metrics(X_scaled, lab)); r.update(external_metrics(lab))
    ag_rows.append(r)
ag_df = pd.DataFrame(ag_rows)
ag_df.to_csv(f"{OUT}/agglomerative_linkage.csv", index=False)
print("\nAgglomerative по linkage:\n", ag_df.round(3))
best_link = ag_df.sort_values("ARI", ascending=False).iloc[0]["linkage"]

#  6. Итоговое сравнение алгоритмов
def run_models(Xd, tag):
    models = {
        "KMeans": KMeans(n_clusters=n_classes, n_init=20, random_state=RANDOM_STATE),
        f"Agglomerative({best_link})": AgglomerativeClustering(n_clusters=n_classes, linkage=best_link),
        "GMM(full)": GaussianMixture(n_components=n_classes, covariance_type="full", random_state=RANDOM_STATE),
        "GMM(diag)": GaussianMixture(n_components=n_classes, covariance_type="diag", random_state=RANDOM_STATE),
        "Birch": Birch(n_clusters=n_classes, threshold=1.5),
        "Spectral(knn)": SpectralClustering(n_clusters=n_classes, affinity="nearest_neighbors",
                                            n_neighbors=10, random_state=RANDOM_STATE),
        "DBSCAN": DBSCAN(eps=float(best_db.eps), min_samples=int(best_db.min_samples)),
    }
    res, labels_store = [], {}
    for name, m in models.items():
        lab = m.fit_predict(Xd)
        labels_store[name] = lab
        r = dict(data=tag, algorithm=name,
                 n_clusters=len(set(lab)) - (1 if -1 in lab else 0))
        r.update(internal_metrics(Xd, lab)); r.update(external_metrics(lab))
        res.append(r)
    return pd.DataFrame(res), labels_store


res1, labs1 = run_models(X_scaled, "scaled")
res2, labs2 = run_models(X_pca, f"PCA{n95}")
final = pd.concat([res1, res2], ignore_index=True)
final.to_csv(f"{OUT}/final_comparison.csv", index=False)
pd.set_option("display.width", 200)
print("\nИтоговое сравнение:\n", final.round(3).to_string(index=False))

# Визуализация результатов (на scaled данных) в проекции PCA 2D
names = list(labs1)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for a, n in zip(axes.ravel(), names):
    a.scatter(X_2d[:, 0], X_2d[:, 1], c=labs1[n], cmap="tab10", s=8)
    a.set_title(f"{n}\nARI={adjusted_rand_score(y_true, labs1[n]):.2f}")
axes.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/clusters_pca2d.png", dpi=150); plt.close()

# Сравнение по ARI/NMI
piv = final.pivot(index="algorithm", columns="data", values=["ARI", "NMI"])
piv.plot(kind="bar", figsize=(11, 5)); plt.xticks(rotation=30, ha="right")
plt.title("Сравнение алгоритмов по внешним метрикам"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/final_metrics.png", dpi=150); plt.close()

best = final.sort_values("ARI", ascending=False).iloc[0]
print(f"\nЛучший алгоритм по ARI: {best.algorithm} на данных '{best.data}' "
      f"(ARI={best.ARI:.3f}, NMI={best.NMI:.3f}, silhouette={best.silhouette:.3f})")

# Таблица соответствия кластеров и классов для лучшего алгоритма
src = labs1 if best.data == "scaled" else labs2
ct = pd.crosstab(y_text.values, src[best.algorithm], rownames=["class"], colnames=["cluster"])
ct.to_csv(f"{OUT}/best_crosstab.csv")
print("\nТаблица сопряжённости:\n", ct)
print(f"\nВсе результаты сохранены в папке ./{OUT}/")