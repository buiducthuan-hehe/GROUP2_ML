"""Lab3 Role E: run B/C's REAL clustering functions on one shared feature matrix.

Run from repository root:
    python -m Lab3.scripts.run_clustering
    python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all

Initial parameter values here are illustrative baselines, not the B/C team's selected optimum.
Exports only actual labels produced by the imported implementations; never fabricates labels.
Does not edit B/C/D algorithm files or the training pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from Lab3.model.algorithms.kmeans import fit_kmeans
from Lab3.model.algorithms.dbscan import run_dbscan
from Lab3.model.algorithms.hierarchical import run_hierarchical

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("age", "annual_income", "spending_score")


def _label_vector(obj: object, n: int, *, model: str) -> np.ndarray | None:
    """Accept only N 1-D finite INTEGER labels (DBSCAN alone permits -1)."""
    try:
        values = np.asarray(obj)
    except (TypeError, ValueError):
        return None
    if values.ndim != 1 or len(values) != n:
        return None
    try:
        numeric = pd.to_numeric(pd.Series(values), errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.round(numeric)):
        return None
    labels = numeric.astype(np.int64)
    if np.any(labels < (-1 if model == "dbscan" else 0)):
        return None
    if len(np.unique(labels)) > n:
        return None
    return labels


def extract_labels(result: object, n: int, model: str) -> np.ndarray:
    """Normalize known model outputs. Refuse ambiguous or unsupported return types."""
    candidates: list[np.ndarray] = []

    def visit(value: object, depth: int = 0) -> None:
        if depth > 3:
            return
        # sklearn-like fitted models (labels_)
        if hasattr(value, "labels_"):
            visit(getattr(value, "labels_"), depth + 1)
            return
        if isinstance(value, dict):
            keys = ("labels", "labels_", "cluster_labels", "predictions")
            found = False
            for key in keys:
                if key in value:
                    found = True
                    visit(value[key], depth + 1)
            if not found:
                return
            return
        if isinstance(value, (tuple, list)) and value and any(
            isinstance(item, (dict, tuple, pd.Series, np.ndarray)) or hasattr(item, "labels_")
            for item in value
        ):
            # May be (model, labels), (labels, centroids), etc.
            # But a plain list of N integer labels must remain one vector.
            simple = _label_vector(value, n, model=model)
            if simple is not None:
                candidates.append(simple)
                return
            for item in value:
                visit(item, depth + 1)
            return
        vector = _label_vector(value, n, model=model)
        if vector is not None:
            candidates.append(vector)

    visit(result)
    unique: list[np.ndarray] = []
    for candidate in candidates:
        if not any(np.array_equal(candidate, previous) for previous in unique):
            unique.append(candidate)
    if len(unique) != 1:
        raise TypeError(
            f"{model}: expected exactly one unambiguous N={n} integer label vector, "
            f"found {len(unique)} (return type {type(result).__name__}). "
            "Inspect this algorithm's return statement; do NOT manufacture labels."
        )
    return unique[0]


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Clean CSV missing: {path}. Run data_preprocessing first.")
    df = pd.read_csv(path)
    required = ("customer_id", *FEATURES)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Clean dataset missing columns: {sorted(missing)}")
    if df.empty or df.customer_id.isna().any() or df.customer_id.duplicated().any():
        raise ValueError("customer_id must be unique and nonempty")
    X = df[list(FEATURES)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Features must contain finite numeric values")
    return df


def run(data: Path, output_dir: Path, scaled_path: Path,
        k: int = 5, eps: float = 0.65, min_samples: int = 5,
        linkage: str = "ward", overwrite: bool = False) -> dict[str, Path]:
    df = load_data(data)
    if k < 2 or k >= len(df):
        raise ValueError("K-Means K must be between 2 and N-1")
    if min_samples < 2 or eps <= 0:
        raise ValueError("DBSCAN requires eps > 0 and min_samples >= 2")

    # Prevent overwriting results produced by B/C or a previous run.
    targets = {model: output_dir / f"{model}_labels.csv"
               for model in ("kmeans", "dbscan", "hierarchical")}
    targets["scaled"] = scaled_path
    targets["metadata"] = output_dir / "role_e_run_metadata.json"
    conflicts = [str(p) for p in targets.values() if p.exists()]
    if conflicts and not overwrite:
        raise FileExistsError(
            "Existing outputs will not be overwritten: " + ", ".join(conflicts)
            + ". Use --overwrite only when you have confirmed they are disposable."
        )

    X = df[list(FEATURES)].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"Real data: {len(df)} customers; shared matrix {X_scaled.shape}")
    print("NOTE: parameters are a BASELINE; B/C must confirm final selected settings.")

    # REAL functions defined in the group's own B/C algorithm files.
    outputs = {
        "kmeans": fit_kmeans(X_scaled, k),
        "dbscan": run_dbscan(X_scaled, eps, min_samples),
        "hierarchical": run_hierarchical(X_scaled, k, linkage=linkage),
    }
    labels = {model: extract_labels(raw, len(df), model)
              for model, raw in outputs.items()}

    # Build EVERYTHING first; write only after all three results validate.
    output_dir.mkdir(parents=True, exist_ok=True)
    scaled_path.parent.mkdir(parents=True, exist_ok=True)
    scaled = pd.DataFrame(X_scaled, columns=FEATURES)
    scaled.insert(0, "customer_id", df.customer_id.to_numpy())
    scaled.to_csv(scaled_path, index=False)
    for model, y in labels.items():
        pd.DataFrame({"customer_id": df.customer_id, "cluster": y}).to_csv(
            targets[model], index=False
        )
        n_clusters = len(set(y) - {-1})
        noise = int((y == -1).sum())
        print(f"{model}: {n_clusters} clusters; {noise} noise; saved {targets[model]}")
    metadata = {
        "note": "E baseline using B/C actual algorithm functions; confirm parameters with B/C",
        "data_file_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "feature_columns": FEATURES,
        "scaler": "StandardScaler",
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "kmeans_k": k, "hierarchical_k": k,
        "hierarchical_linkage": linkage,
        "dbscan_eps": eps, "dbscan_min_samples": min_samples,
        "n_samples": len(df),
    }
    targets["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved scaling matrix:", scaled_path)
    print("Saved run metadata:", targets["metadata"])
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute REAL group K-Means/DBSCAN/Hierarchical")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/customers_clean.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "report/eval_result")
    parser.add_argument("--scaled-output", type=Path,
                        default=ROOT / "data/processed/customers_scaled.csv")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--eps", type=float, default=0.65)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--linkage", choices=("ward", "complete", "average", "single"), default="ward")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.scaled_output, args.k,
        args.eps, args.min_samples, args.linkage, args.overwrite)


if __name__ == "__main__":
    main()
