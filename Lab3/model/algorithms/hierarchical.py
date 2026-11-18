"""Hierarchical (Agglomerative) clustering cho Lab3 (Thanh vien C)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

try:
    from Lab3.paths import EVAL_RESULT_DIR, FIGURES_DIR
    from Lab3.model.algorithms.dbscan import load_features
except ImportError:
    from paths import EVAL_RESULT_DIR, FIGURES_DIR
    from model.algorithms.dbscan import load_features


# ---------------------------------------------------------------- mo hinh
def run_hierarchical(X, n_clusters, linkage="ward"):
    """Chay Agglomerative Clustering, tra ve mang nhan 0..n_clusters-1.

    Luu y: linkage='ward' bat buoc dung khoang cach Euclid.
    """
    return AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(X)


def compare_linkages(X, n_clusters, linkages=("ward", "complete", "average", "single")):
    """So sanh cac kieu linkage bang silhouette va kich thuoc cum."""
    rows = []
    for lk in linkages:
        labels = run_hierarchical(X, n_clusters, lk)
        sizes = np.bincount(labels)
        rows.append({
            "linkage": lk,
            "n_clusters": int(len(sizes)),
            "silhouette": float(silhouette_score(X, labels)) if len(sizes) > 1 else np.nan,
            "min_cluster_size": int(sizes.min()),
            "max_cluster_size": int(sizes.max()),
        })
    return pd.DataFrame(rows)


def silhouette_by_k(X, k_range=range(2, 11), linkage="ward"):
    """Silhouette theo so cum k, dung de doi chieu khi cat dendrogram."""
    rows = []
    for k in k_range:
        labels = run_hierarchical(X, k, linkage)
        rows.append({"n_clusters": k, "silhouette": float(silhouette_score(X, labels))})
    return pd.DataFrame(rows)


def suggest_n_clusters(X, method="ward", max_clusters=10):
    """Goi y k theo khoang cach gop lon nhat (cat dendrogram o 'buoc nhay' lon nhat)."""
    Z = scipy_linkage(X, method=method)
    gaps = np.diff(Z[:, 2])  # chenh lech khoang cach giua cac lan gop lien tiep
    n = len(X)
    # sau lan gop thu i (0-based) con n-(i+1) cum; cat sau lan gop i => k = n-(i+1)
    best_k, best_gap = None, -1.0
    for i, g in enumerate(gaps):
        k = n - (i + 1)
        if 2 <= k <= max_clusters and g > best_gap:
            best_k, best_gap = k, g
    return best_k


# ---------------------------------------------------------------- ve hinh
def plot_dendrogram(X, method="ward", save_path=None, truncate=True, p=30):
    """Ve dendrogram bang scipy. truncate=True gop bot la cho de doc (~200 diem)."""
    Z = scipy_linkage(X, method=method)
    fig, ax = plt.subplots(figsize=(10, 5))
    if truncate:
        dendrogram(Z, truncate_mode="lastp", p=p, show_leaf_counts=True, ax=ax)
    else:
        dendrogram(Z, no_labels=True, ax=ax)
    ax.set_title(f"Dendrogram (linkage={method})")
    ax.set_xlabel("Cum (so trong ngoac la so diem)")
    ax.set_ylabel("Khoang cach")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Z


def plot_hierarchical(X, labels, feature_idx=(1, 2), feature_names=None, save_path=None):
    """Scatter 2D theo nhan cum."""
    labels = np.asarray(labels)
    i, j = feature_idx
    names = feature_names or [f"feature_{i}", f"feature_{j}"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(X[m, i], X[m, j], label=f"Cum {c}", s=30)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title("Hierarchical clustering")
    ax.legend()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- xuat ket qua
def save_results(df, labels, params, out_dir=EVAL_RESULT_DIR):
    """Luu nhan cum (customer_id, cluster) va tham so de E dung."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_col = "customer_id" if "customer_id" in df.columns else df.columns[0]
    pd.DataFrame({"customer_id": df[id_col], "cluster": labels}).to_csv(
        out_dir / "hierarchical_labels.csv", index=False
    )
    with open(out_dir / "hierarchical_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False, default=float)


if __name__ == "__main__":
    df, X = load_features()
    plot_dendrogram(X, "ward", FIGURES_DIR / "hierarchical_dendrogram.png")

    k_gap = suggest_n_clusters(X, "ward")
    sil_table = silhouette_by_k(X)
    print("k goi y tu dendrogram:", k_gap)
    print(sil_table)
    EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    sil_table.to_csv(EVAL_RESULT_DIR / "hierarchical_silhouette_by_k.csv", index=False)

    # Chon k co silhouette cao nhat; doi chieu voi k_gap trong bao cao
    k = int(sil_table.sort_values("silhouette", ascending=False).iloc[0]["n_clusters"])
    compare_linkages(X, k).to_csv(EVAL_RESULT_DIR / "hierarchical_linkage_compare.csv", index=False)

    labels = run_hierarchical(X, k, "ward")
    plot_hierarchical(X, labels, feature_idx=(1, 2),
                      feature_names=["annual_income (scaled)", "spending_score (scaled)"],
                      save_path=FIGURES_DIR / "hierarchical_scatter.png")
    save_results(df, labels, {"linkage": "ward", "n_clusters": k, "k_from_dendrogram": k_gap})