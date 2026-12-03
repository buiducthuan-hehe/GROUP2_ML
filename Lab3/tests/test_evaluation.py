"""Unit tests use synthetic data only; never presented as real model results."""
import numpy as np
import pandas as pd
import pytest

from Lab3.scripts.evaluate import (
    evaluate_assignments, load_labels, load_scaled_features,
)


def sample_customers():
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6],
        "gender": ["Male", "Male", "Female", "Female", "Female", "Male"],
        "age": [20, 21, 22, 50, 51, 52],
        "annual_income": [15, 16, 17, 80, 81, 82],
        "spending_score": [10, 11, 12, 90, 91, 92],
    })


def test_valid_two_clusters():
    metrics, profile = evaluate_assignments(sample_customers(), {
        "kmeans": np.array([0, 0, 0, 1, 1, 1])
    })
    assert metrics.iloc[0].n_clusters == 2
    assert metrics.iloc[0].silhouette > 0
    assert profile["kmeans"].customer_count.sum() == 6
    assert "description" in profile["kmeans"].columns


def test_dbscan_excludes_noise():
    metrics, profiles = evaluate_assignments(sample_customers(), {
        "dbscan": np.array([-1, 0, 0, 1, 1, -1])
    })
    assert metrics.iloc[0].noise_count == 2
    assert metrics.iloc[0].coverage_pct == pytest.approx(66.67, abs=.01)
    assert profiles["dbscan"].customer_count.sum() == 4


def test_single_cluster_no_silhouette():
    metrics, _ = evaluate_assignments(sample_customers(), {
        "hierarchical": np.zeros(6, dtype=int)
    })
    assert np.isnan(metrics.iloc[0].silhouette)


def test_dbscan_all_noise_has_zero_clusters():
    metrics, profiles = evaluate_assignments(sample_customers(), {
        "dbscan": np.full(6, -1, dtype=int)
    })
    assert metrics.iloc[0].n_clusters == 0
    assert metrics.iloc[0].noise_count == 6
    assert np.isnan(metrics.iloc[0].silhouette)
    assert profiles["dbscan"].empty


def test_wrong_ids_rejected(tmp_path):
    filename = tmp_path / "labels.csv"
    pd.DataFrame({"customer_id": [1, 2, 3, 4, 5, 100],
                  "cluster": [0, 0, 0, 1, 1, 1]}).to_csv(filename, index=False)
    with pytest.raises(ValueError, match="exactly"):
        load_labels(filename, sample_customers())


def test_reordered_ids_auto_aligned(tmp_path):
    filename = tmp_path / "labels.csv"
    pd.DataFrame({"customer_id": [6, 5, 4, 3, 2, 1],
                  "cluster": [1, 1, 1, 0, 0, 0]}).to_csv(filename, index=False)
    assert load_labels(filename, sample_customers()).tolist() == [0, 0, 0, 1, 1, 1]


def test_invalid_fractional_label_rejected(tmp_path):
    filename = tmp_path / "labels.csv"
    pd.DataFrame({"customer_id": [1, 2, 3, 4, 5, 6],
                  "cluster": [0, 0, .5, 1, 1, 1]}).to_csv(filename, index=False)
    with pytest.raises(ValueError, match="integers"):
        load_labels(filename, sample_customers())


def test_label_length_mismatch_rejected():
    with pytest.raises(ValueError, match="one per customer"):
        evaluate_assignments(sample_customers(), {"kmeans": [0, 1]})


def test_common_scaled_matrix_reordered(tmp_path):
    filename = tmp_path / "scaled.csv"
    df = sample_customers()[["customer_id", "age", "annual_income", "spending_score"]]
    df.iloc[::-1].to_csv(filename, index=False)
    matrix = load_scaled_features(filename, sample_customers())
    np.testing.assert_array_equal(matrix[:, 0], [20, 21, 22, 50, 51, 52])
