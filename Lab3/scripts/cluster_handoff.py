"""Safe export function for B/C to hand real cluster labels to E.

This module never trains a model or fabricates assignments.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

MODELS = {"kmeans", "dbscan", "hierarchical"}


def export_labels(customer_ids, predicted_labels, model: str, output_dir: str | Path) -> Path:
    """Save true, already-computed labels with stable customer_id alignment."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose {sorted(MODELS)}")
    ids = pd.Series(customer_ids).reset_index(drop=True)
    labels = pd.Series(predicted_labels).reset_index(drop=True)
    if ids.empty or len(ids) != len(labels):
        raise ValueError("IDs and labels must have the same nonzero length")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("customer_id must be unique and non-null")
    numeric = pd.to_numeric(labels, errors="raise")
    if numeric.isna().any() or not np.isfinite(numeric.astype(float)).all():
        raise ValueError("cluster labels must be finite integers")
    if (numeric % 1 != 0).any():
        raise ValueError("cluster labels must be integers")
    if model != "dbscan" and (numeric < 0).any():
        raise ValueError("Only DBSCAN uses negative labels (-1 for noise)")
    if model == "dbscan" and (numeric < -1).any():
        raise ValueError("DBSCAN noise must have label -1")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{model}_labels.csv"
    pd.DataFrame({"customer_id": ids, "cluster": numeric.astype(int)}).to_csv(dest, index=False)
    return dest
