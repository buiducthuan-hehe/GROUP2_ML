"""Test cho model/algorithms/dbscan.py (Thanh vien C)."""
import numpy as np
import pandas as pd
import pytest  # type: ignore[import-not-found]
from sklearn.datasets import make_blobs

try:
    from Lab3.model.algorithms.dbscan import (
        plot_dbscan, plot_k_distance, run_dbscan, save_results,
        select_best_params, summarize_labels, tune_dbscan,
    )
except ImportError:
    from model.algorithms.dbscan import (
        plot_dbscan, plot_k_distance, run_dbscan, save_results,
        select_best_params, summarize_labels, tune_dbscan,
    )


@pytest.fixture
def X():
    data, _ = make_blobs(n_samples=150, centers=3, cluster_std=0.5, random_state=42)
    return data


def test_run_dbscan_labels_length(X):
    labels = run_dbscan(X, eps=0.8, min_samples=5)
    assert len(labels) == len(X)


def test_run_dbscan_finds_clusters(X):
    labels = run_dbscan(X, eps=0.8, min_samples=5)
    assert len(set(labels) - {-1}) >= 2


def test_all_noise_does_not_crash(X):
    labels = run_dbscan(X, eps=1e-6, min_samples=5)
    assert set(labels) == {-1}
    info = summarize_labels(X, labels)
    assert info["n_clusters"] == 0
    assert info["noise_ratio"] == 1.0
    assert np.isnan(info["silhouette"])


def test_tune_dbscan_columns_and_rows(X):
    res = tune_dbscan(X, eps_list=[0.3, 0.8], min_samples_list=[3, 5])
    assert isinstance(res, pd.DataFrame)
    assert len(res) == 4
    for col in ["eps", "min_samples", "n_clusters", "n_noise", "noise_ratio", "silhouette"]:
        assert col in res.columns


def test_tune_with_all_noise_grid(X):
    res = tune_dbscan(X, eps_list=[1e-6], min_samples_list=[5])
    assert select_best_params(res) is None


def test_select_best_params(X):
    res = tune_dbscan(X, eps_list=[0.5, 0.8, 1.2], min_samples_list=[4, 5])
    best = select_best_params(res, max_noise_ratio=0.5)
    assert best is not None
    assert best["n_clusters"] >= 2


def test_reproducible(X):
    a = run_dbscan(X, 0.8, 5)
    b = run_dbscan(X, 0.8, 5)
    assert np.array_equal(a, b)


def test_plots_and_save(X, tmp_path):
    labels = run_dbscan(X, 0.8, 5)
    plot_k_distance(X, 5, tmp_path / "k.png")
    plot_dbscan(X, labels, feature_idx=(0, 1), save_path=tmp_path / "s.png")
    assert (tmp_path / "k.png").exists()
    assert (tmp_path / "s.png").exists()

    df = pd.DataFrame({"customer_id": range(len(X))})
    save_results(df, labels, {"eps": 0.8, "min_samples": 5}, out_dir=tmp_path)
    saved = pd.read_csv(tmp_path / "dbscan_labels.csv")
    assert list(saved.columns) == ["customer_id", "cluster"]
    assert len(saved) == len(X)