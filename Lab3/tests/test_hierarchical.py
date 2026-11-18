"""Test cho model/algorithms/hierarchical.py (Thanh vien C)."""
import numpy as np
import pandas as pd
import pytest  # type: ignore[import-not-found]
from sklearn.datasets import make_blobs

try:
    from Lab3.model.algorithms.hierarchical import (
        compare_linkages, plot_dendrogram, plot_hierarchical, run_hierarchical,
        save_results, silhouette_by_k, suggest_n_clusters,
    )
except ImportError:
    from model.algorithms.hierarchical import (
        compare_linkages, plot_dendrogram, plot_hierarchical, run_hierarchical,
        save_results, silhouette_by_k, suggest_n_clusters,
    )


@pytest.fixture
def X():
    data, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.5, random_state=42)
    return data


@pytest.mark.parametrize("k", [2, 3, 5])
def test_run_hierarchical_gives_k_clusters(X, k):
    labels = run_hierarchical(X, n_clusters=k)
    assert len(labels) == len(X)
    assert len(set(labels)) == k


@pytest.mark.parametrize("lk", ["ward", "complete", "average", "single"])
def test_all_linkages_run(X, lk):
    labels = run_hierarchical(X, 3, linkage=lk)
    assert len(set(labels)) == 3


def test_compare_linkages(X):
    res = compare_linkages(X, 3)
    assert isinstance(res, pd.DataFrame)
    assert set(res["linkage"]) == {"ward", "complete", "average", "single"}
    assert "silhouette" in res.columns


def test_silhouette_by_k(X):
    res = silhouette_by_k(X, k_range=range(2, 6))
    assert list(res["n_clusters"]) == [2, 3, 4, 5]


def test_suggest_n_clusters_on_blobs(X):
    assert suggest_n_clusters(X) == 3


def test_reproducible(X):
    assert np.array_equal(run_hierarchical(X, 3), run_hierarchical(X, 3))


def test_plots_and_save(X, tmp_path):
    labels = run_hierarchical(X, 3)
    plot_dendrogram(X, "ward", tmp_path / "d.png")
    plot_hierarchical(X, labels, feature_idx=(0, 1), save_path=tmp_path / "s.png")
    assert (tmp_path / "d.png").exists()
    assert (tmp_path / "s.png").exists()

    df = pd.DataFrame({"customer_id": range(len(X))})
    save_results(df, labels, {"linkage": "ward", "n_clusters": 3}, out_dir=tmp_path)
    saved = pd.read_csv(tmp_path / "hierarchical_labels.csv")
    assert list(saved.columns) == ["customer_id", "cluster"]