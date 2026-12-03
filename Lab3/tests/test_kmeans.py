import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from Lab3.model.algorithms import kmeans


class TestCustomerKMeans(unittest.TestCase):
    def test_export_and_cluster_alignment(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            lab = Path(directory)
            clean = lab / "clean.csv"
            frame = pd.DataFrame(rng.normal(size=(30, len(kmeans.FEATURE_COLUMNS))),
                                 columns=kmeans.FEATURE_COLUMNS)
            frame.insert(0, "customer_id", range(301, 331))
            frame.to_csv(clean, index=False)
            output = lab / "report" / "eval_result"
            figures = lab / "report" / "figures"
            with patch.object(kmeans, "CLEAN_DATA_PATH", clean), patch.object(kmeans, "EVAL_RESULT_DIR", output), patch.object(kmeans, "FIGURES_DIR", figures):
                scores, chosen_k, assignments, centers = kmeans.run_analysis()

            scaled = pd.read_csv(lab / "customers_scaled.csv")
            self.assertEqual(list(scaled.columns), ["customer_id", *kmeans.FEATURE_COLUMNS])
            self.assertEqual(list(scaled.customer_id), list(frame.customer_id))
            np.testing.assert_allclose(scaled[kmeans.FEATURE_COLUMNS].mean(), 0, atol=1e-10)
            np.testing.assert_allclose(scaled[kmeans.FEATURE_COLUMNS].std(ddof=0), 1)
            self.assertEqual(list(scores.K), list(range(2, 11)))
            self.assertEqual(chosen_k, scores.loc[scores.Silhouette.idxmax(), "K"])
            self.assertEqual(assignments.cluster.nunique(), chosen_k)
            means = assignments.groupby("cluster")[kmeans.FEATURE_COLUMNS].mean()
            np.testing.assert_allclose(centers[kmeans.FEATURE_COLUMNS], means)
            for name in ["k_scores.csv", "customer_clusters.csv", "cluster_centers.csv"]:
                self.assertGreater((output / name).stat().st_size, 0)
            self.assertTrue((figures / "elbow_silhouette.png").is_file())
