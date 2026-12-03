"""Preflight for Lab3 Role E integration, never modifies project files.

Run: python -m Lab3.scripts.check_role_e
"""
from __future__ import annotations

import argparse
from pathlib import Path

LAB3_ROOT = Path(__file__).resolve().parents[1]


def check_project(root: Path = LAB3_ROOT) -> list[tuple[str, str, str]]:
    """Return (component, status, relative_path), no files are created."""
    files = {
        "A: cleaned dataset": "data/processed/customers_clean.csv",
        "B: feature engineering": "data/scripts/feature_engineering.py",
        "B: K-Means": "model/algorithms/kmeans.py",
        "C: DBSCAN": "model/algorithms/dbscan.py",
        "C: Hierarchical": "model/algorithms/hierarchical.py",
        "B/C: training pipeline": "scripts/training.py",
        "D: image segmentation": "scripts/image_segmentation.py",
        "E: evaluation": "scripts/evaluate.py",
        "E: integration": "main.py",
        "B/C: same scaled features": "data/processed/customers_scaled.csv",
        "B: K-Means labels": "report/eval_result/kmeans_labels.csv",
        "C: DBSCAN labels": "report/eval_result/dbscan_labels.csv",
        "C: Hierarchical labels": "report/eval_result/hierarchical_labels.csv",
    }
    results = []
    for description, relpath in files.items():
        path = root / relpath
        if not path.is_file():
            status = "MISSING"
        elif path.suffix == ".py" and not path.read_text(encoding="utf-8-sig").strip():
            status = "EMPTY"
        elif path.stat().st_size == 0:
            status = "EMPTY"
        else:
            status = "FOUND"
        results.append((description, status, relpath))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check Lab3 integration readiness; does not run models")
    parser.add_argument("--root", type=Path, default=LAB3_ROOT)
    args = parser.parse_args(argv)
    print("\nLAB3 – ROLE E PRE-FLIGHT (read-only)\n")
    for name, status, path in check_project(args.root):
        print(f"[{status:7}] {name}: {path}")
    print("\nFOUND means the file exists and is nonempty; it does NOT prove correct models or real labels.")
    print("A/B/C data exports remain the responsibility of their owners.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
