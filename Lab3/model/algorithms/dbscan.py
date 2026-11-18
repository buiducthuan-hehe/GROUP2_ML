"""DBSCAN clustering cho Lab3 (Thanh vien C).

Quy uoc: nhan -1 la noise (diem nhieu), KHONG phai mot cum.
"""
import json

import matplotlib

matplotlib.use("Agg")  # khong can mo cua so khi chay test / script
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:  # chay khi Lab3 nam trong package Lab3 (vd: pytest tu thu muc goc repo)
    from Lab3.config import FEATURE_COLUMNS, RANDOM_STATE
    from Lab3.paths import CLEAN_DATA_PATH, EVAL_RESULT_DIR, FIGURES_DIR
except ImportError:  # chay khi dung o trong thu muc Lab3
    from config import FEATURE_COLUMNS, RANDOM_STATE
    from paths import CLEAN_DATA_PATH, EVAL_RESULT_DIR, FIGURES_DIR


# ---------------------------------------------------------------- du lieu
def load_features(path=CLEAN_DATA_PATH, cols=None, scale=True):
    """Doc du lieu sach cua A. Tra ve (df, X)."""
    cols = list(cols) if cols is not None else list(FEATURE_COLUMNS)
    df = pd.read_csv(path)
    X = df[cols].to_numpy(dtype=float)
    if scale:  # chuan hoa lai cung khong sao neu A da chuan hoa
        X = StandardScaler().fit_transform(X)
    return df, X


# ---------------------------------------------------------------- mo hinh
def run_dbscan(X, eps, min_samples):
    """Chay DBSCAN, tra ve mang nhan (-1 la noise)."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def summarize_labels(X, labels):
    """Thong ke: so cum, so noise, ti le noise, silhouette (bo qua noise)."""
    labels = np.asarray(labels)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    n_noise = int((~mask).sum())
    sil = np.nan
    # silhouette chi tinh duoc khi co >= 2 cum va so diem > so cum
    if n_clusters >= 2 and mask.sum() > n_clusters:
        sil = float(silhouette_score(X[mask], labels[mask]))
    return {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": n_noise / len(labels),
        "silhouette": sil,
    }


def tune_dbscan(X, eps_list, min_samples_list):
    """Quet luoi eps x min_samples, tra ve DataFrame ket qua."""
    rows = []
    for eps in eps_list:
        for ms in min_samples_list:
            labels = run_dbscan(X, eps, ms)
            row = {"eps": float(eps), "min_samples": int(ms)}
            row.update(summarize_labels(X, labels))
            rows.append(row)
    return pd.DataFrame(
        rows,
        columns=["eps", "min_samples", "n_clusters", "n_noise",
                 "noise_ratio", "silhouette"],
    )


def select_best_params(results, max_noise_ratio=0.2, min_clusters=2, max_clusters=8):
    """Chon tham so tot: silhouette cao nhat trong cac cau hinh hop ly.

    Hop ly = so cum trong [min_clusters, max_clusters] va ti le noise <= nguong.
    Tra ve dict, hoac None neu khong cau hinh nao thoa.
    """
    ok = results[
        results["n_clusters"].between(min_clusters, max_clusters)
        & (results["noise_ratio"] <= max_noise_ratio)
        & results["silhouette"].notna()
    ]
    if ok.empty:
        return None
    return ok.sort_values("silhouette", ascending=False).iloc[0].to_dict()


# ---------------------------------------------------------------- ve hinh
def _finish(fig, save_path):
    if save_path is not None:
        save_path = _ensure_parent(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _ensure_parent(path):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_k_distance(X, k, save_path=None):
    """Ve k-distance graph de chon eps (tim diem 'khuyu tay')."""
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dist, _ = nn.kneighbors(X)
    k_dist = np.sort(dist[:, -1])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_dist)
    ax.set_xlabel("Diem du lieu (sap xep tang dan)")
    ax.set_ylabel(f"Khoang cach toi lang gieng thu {k}")
    ax.set_title(f"k-distance graph (k={k})")
    ax.grid(alpha=0.3)
    _finish(fig, save_path)
    return k_dist


def plot_dbscan(X, labels, feature_idx=(1, 2), feature_names=None, save_path=None):
    """Scatter 2D, noise to mau xam hinh x. feature_idx = 2 cot de ve."""
    labels = np.asarray(labels)
    i, j = feature_idx
    names = feature_names or [f"feature_{i}", f"feature_{j}"]
    fig, ax = plt.subplots(figsize=(7, 5))
    noise = labels == -1
    ax.scatter(X[noise, i], X[noise, j], c="lightgray", marker="x", label="Noise")
    for c in sorted(set(labels[~noise])):
        m = labels == c
        ax.scatter(X[m, i], X[m, j], label=f"Cum {c}", s=30)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title("DBSCAN clustering")
    ax.legend()
    _finish(fig, save_path)


# ---------------------------------------------------------------- xuat ket qua
def save_results(df, labels, params, out_dir=EVAL_RESULT_DIR):
    """Luu nhan cum + tham so de E dung. Cot customer_id, cluster (-1 = noise)."""
    out_dir = _ensure_parent(out_dir / "x").parent
    id_col = "customer_id" if "customer_id" in df.columns else df.columns[0]
    pd.DataFrame({"customer_id": df[id_col], "cluster": labels}).to_csv(
        out_dir / "dbscan_labels.csv", index=False
    )
    with open(out_dir / "dbscan_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False, default=float)


if __name__ == "__main__":
    df, X = load_features()
    min_samples = 5
    plot_k_distance(X, min_samples, FIGURES_DIR / "dbscan_k_distance.png")

    results = tune_dbscan(
        X, eps_list=np.round(np.arange(0.2, 0.85, 0.05), 2),
        min_samples_list=range(3, 11),
    )
    EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(EVAL_RESULT_DIR / "dbscan_tuning.csv", index=False)

    best = select_best_params(results)
    if best is None:
        print("Khong co cau hinh thoa dieu kien, xem dbscan_tuning.csv va noi long nguong.")
    else:
        print("Tham so tot nhat:", best)
        labels = run_dbscan(X, best["eps"], int(best["min_samples"]))
        plot_dbscan(X, labels, feature_idx=(1, 2),
                    feature_names=["annual_income (scaled)", "spending_score (scaled)"],
                    save_path=FIGURES_DIR / "dbscan_scatter.png")
        save_results(df, labels, best)