import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.model import (FEATURES, LABELS, METRICS_PATH, MODEL_PATH, MODEL_VERSION, SEGMENTS,
                       VARIANCE_TARGET, build, load_data, preprocess)

SEED = 42
MAX_NOISE = 0.15   # a DBSCAN run that labels more than 15% of countries as noise is not a usable segmentation


def stability(Z, labels, k, runs=20):
    """Re-cluster random 80% subsamples and compare with the full clustering (ARI, 1 = identical)."""
    rng = np.random.RandomState(0)
    out = []
    for _ in range(runs):
        i = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        km = KMeans(k, n_init=10, random_state=int(rng.randint(1_000_000))).fit(Z[i])
        out.append(adjusted_rand_score(labels, km.predict(Z)))
    return float(np.mean(out))


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X = df[FEATURES]
    quality = {"rows": len(df), "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
               "dtypes": {c: str(t) for c, t in X.dtypes.items()}}

    skew_before = {f: float(skew(X[f])) for f in FEATURES}
    prep = preprocess()
    S = prep.fit_transform(X)
    skew_after = {f: float(skew(S[:, i])) for i, f in enumerate(FEATURES)}

    full = PCA(random_state=SEED).fit(S)
    ratio = full.explained_variance_ratio_
    n_comp = int(np.searchsorted(np.cumsum(ratio), VARIANCE_TARGET) + 1)
    loadings = pd.DataFrame(full.components_[:2].T, index=FEATURES, columns=["PC1", "PC2"])
    if loadings.loc["gdpp", "PC1"] < 0:           # orient PC1 so higher means more developed
        loadings["PC1"] *= -1
    Z = PCA(n_components=n_comp, random_state=SEED).fit_transform(S)

    sweep = []
    for k in range(2, 8):
        lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)
        sweep.append({"k": k, "silhouette": float(silhouette_score(Z, lab))})

    model = build(n_comp, 3, SEED).fit(X)
    km = model.named_steps["km"]
    labels = km.labels_
    Zm = model[:-1].transform(X)
    pc1 = Zm[:, 0] * (1 if np.corrcoef(Zm[:, 0], df["gdpp"])[0, 1] > 0 else -1)
    order = np.argsort([pc1[labels == g].mean() for g in range(3)])      # low to high development
    name_of = {int(g): SEGMENTS[r] for r, g in enumerate(order)}
    sil_km = float(silhouette_score(Zm, labels))
    ari = stability(Zm, labels, 3)

    best = None
    for eps in np.arange(0.4, 3.01, 0.1):
        for ms in (3, 4, 5, 6, 8, 10):
            lab = DBSCAN(eps=float(eps), min_samples=ms).fit_predict(Zm)
            core = lab != -1
            if len(set(lab[core])) < 2 or (~core).mean() > MAX_NOISE:
                continue
            s = float(silhouette_score(Zm[core], lab[core]))
            if best is None or s > best["silhouette"]:
                best = {"eps": round(float(eps), 1), "min_samples": ms, "silhouette": s,
                        "clusters": len(set(lab[core])), "noise": int((~core).sum()),
                        "sizes": [int((lab == c).sum()) for c in sorted(set(lab[core]))]}

    centroid_dist = np.linalg.norm(Zm - km.cluster_centers_[labels], axis=1)
    profiles = {}
    for g in range(3):
        m = labels == g
        profiles[name_of[g]] = {"size": int(m.sum()), "mean": {f: float(df.loc[m, f].mean()) for f in FEATURES},
                                "examples": df.loc[m].iloc[np.argsort(centroid_dist[m])[:6]].country.tolist()}
    quantiles = {name_of[g]: np.quantile(centroid_dist[labels == g], np.linspace(0, 1, 101)).tolist()
                 for g in range(3)}

    stats = {f: {"min": float(X[f].min()), "max": float(X[f].max()), "median": float(X[f].median()),
                 "p01": float(X[f].quantile(.01)), "p99": float(X[f].quantile(.99))} for f in FEATURES}

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "names": name_of, "countries": df["country"].tolist(), "embedding": Zm}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "rows": len(df), "quality": quality, "skew_before": skew_before,
        "skew_after": skew_after, "explained_variance": ratio.tolist(), "n_components": n_comp,
        "loadings": loadings.round(3).to_dict(), "k_sweep": sweep,
        "kmeans": {"k": 3, "silhouette": sil_km, "stability_ari": ari, "sizes": {name_of[g]: int((labels == g).sum()) for g in range(3)}},
        "dbscan": best, "profiles": profiles, "distance_quantiles": quantiles, "feature_stats": stats,
        "overall_mean": {f: float(df[f].mean()) for f in FEATURES},
    }, indent=2))
    print("PCs", n_comp, "| K-Means k=3 silhouette", round(sil_km, 3), "ARI", round(ari, 3), "| DBSCAN", best)
    print({n: p["size"] for n, p in profiles.items()})


if __name__ == "__main__":
    main()
