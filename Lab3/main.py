"""Lab3 Role E integrator. Run from repo root: python -m Lab3.main"""
from __future__ import annotations
import argparse
from pathlib import Path

from Lab3.scripts.evaluate import (
    MODELS, evaluate_assignments, load_customers, load_labels,
    load_scaled_features, save_report,
)
from Lab3.scripts.demo_web import build_demo
from Lab3.scripts.final_report import build_final_report

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description="Role E – evaluate B/C cluster labels")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/customers_clean.csv")
    parser.add_argument("--labels-dir", type=Path, default=ROOT / "report/eval_result")
    parser.add_argument("--output", type=Path, default=ROOT / "report/eval_result")
    parser.add_argument("--scaled-features", type=Path, default=None,
                        help="Optional CSV of the exact 3 scaled features used by B and C")
    parser.add_argument("--no-demo", action="store_true", help="Skip HTML demo generation")
    parser.add_argument("--require-all", action="store_true", help="Require labels from all three B/C models")
    parser.add_argument("--require-scaled", action="store_true", help="Require exact scaled matrix from B/C")
    args = parser.parse_args(argv)
    if not args.data.is_file():
        parser.error(f"Missing {args.data}. Run python -m Lab3.data.scripts.data_preprocessing")
    if args.require_scaled and args.scaled_features is None:
        parser.error("Final comparison requires --scaled-features from B/C")
    customers = load_customers(args.data)
    labels = {}
    for model in MODELS:
        filename = args.labels_dir / f"{model}_labels.csv"
        if filename.is_file():
            labels[model] = load_labels(filename, customers)
    if not labels:
        parser.error("No real model labels provided. Expected <model>_labels.csv in "
                     f"{args.labels_dir} (model = kmeans/dbscan/hierarchical). "
                     "Do not create fake results for the final report.")
    if args.require_all and any(m not in labels for m in MODELS):
        parser.error("Final comparison requires all three real label CSV files")
    if args.scaled_features:
        X = load_scaled_features(args.scaled_features, customers)
        scaling_note = "Ma trận đặc trưng do B/C cung cấp (đúng cùng không gian huấn luyện nếu được xác nhận)"
    else:
        X = None
        scaling_note = "StandardScaler fit trên dữ liệu sạch CHỈ để đánh giá; phải xác nhận B/C train nhất quán"
    comparison, profiles = evaluate_assignments(customers, labels, feature_matrix=X)
    save_report(comparison, profiles, customers, labels, args.output, scaling_note)
    build_final_report(customers, comparison, profiles, args.output, ROOT / "images/output", scaling_note)
    if not args.no_demo:
        image_dir = ROOT / "images/output"
        build_demo(comparison, profiles, args.output, image_dir)
    print("\n=== LAB3 – ROLE E ===")
    print(comparison.to_string(index=False))
    print("\nSaved reports in:", args.output)
    if not args.no_demo:
        print("Open demo:", args.output / "demo.html")
    missing = [model for model in MODELS if model not in labels]
    if missing:
        print("Not evaluated (no real labels supplied):", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
