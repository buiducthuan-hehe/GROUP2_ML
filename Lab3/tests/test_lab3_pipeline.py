"""Integration test of Role E's offline report pipeline using synthetic data."""
import numpy as np
import pandas as pd
import pytest

from Lab3.main import main


def sample_data(tmp_path):
    cleaned = tmp_path / "customers_clean.csv"
    pd.DataFrame({
        "customer_id": list(range(1, 7)),
        "gender": ["Female", "Male"] * 3,
        "age": [20, 21, 22, 50, 51, 52],
        "annual_income": [15, 16, 17, 80, 81, 82],
        "spending_score": [10, 11, 12, 90, 91, 92],
    }).to_csv(cleaned, index=False)
    labels = tmp_path / "labels"
    labels.mkdir()
    pd.DataFrame({"customer_id": list(range(1, 7)),
                  "cluster": [0, 0, 0, 1, 1, 1]}).to_csv(labels / "kmeans_labels.csv", index=False)
    return cleaned, labels


def test_full_evaluation_writes_reports_figures_html(tmp_path):
    customers, labels = sample_data(tmp_path)
    output = tmp_path / "results"
    assert main(["--data", str(customers), "--labels-dir", str(labels),
                 "--output", str(output)]) == 0
    for filename in ("model_comparison.csv", "kmeans_cluster_profile.csv",
                     "FINAL_REPORT.md", "kmeans_scatter.png",
                     "silhouette_comparison.png", "demo.html"):
        assert (output / filename).is_file(), filename
    comparison = pd.read_csv(output / "model_comparison.csv")
    assert comparison.iloc[0].model == "kmeans"
    assert comparison.iloc[0].n_clusters == 2


def test_missing_predictions_fails_loudly(tmp_path):
    customers, labels = sample_data(tmp_path)
    (labels / "kmeans_labels.csv").unlink()
    with pytest.raises(SystemExit) as exc:
        main(["--data", str(customers), "--labels-dir", str(labels),
              "--output", str(tmp_path / "results")])
    assert exc.value.code == 2
