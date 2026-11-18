"""Lab 2: 3 chronological CV folds, choose among four custom ML algorithms, refit.

Run: python -X utf8 -m Lab2.scripts.training
This script NEVER reads the internal Test split.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from Lab2.config import SEED, FOLDS, TEST_START, STORES, FAMILIES, HORIZON
from Lab2.paths import MODEL, REPORT, RESULTS
from Lab2.data.scripts.feature_engineering import (
    load_data, create_window, make_training_data, make_preprocessor,
    baseline_7d, regression_metrics,
)
from Lab2.model.algorithms.linear_regression import MyLinearRegression
from Lab2.model.algorithms.decision_tree import MyDecisionTreeRegressor
from Lab2.model.algorithms.random_forest import MyRandomForestRegressor
from Lab2.model.algorithms.gradient_boosting import MyGradientBoostingRegressor


def model_candidates():
    """A small, fixed configuration for each of the four LAB algorithms."""
    return {
        "linear_regression": lambda: MyLinearRegression(
            random_state=SEED, batch_size=128, epochs=100, learning_rate=0.1),
        "decision_tree": lambda: MyDecisionTreeRegressor(
            max_depth=6, min_samples_split=10, min_samples_leaf=5, random_state=SEED),
        "random_forest": lambda: MyRandomForestRegressor(
            n_estimators=5, max_depth=6, min_samples_split=10,
            min_samples_leaf=5, random_state=SEED),
        "gradient_boosting": lambda: MyGradientBoostingRegressor(
            n_estimators=8, max_depth=3, learning_rate=0.1,
            min_samples_split=10, min_samples_leaf=5, random_state=SEED),
    }


def new_pipeline(regressor):
    return Pipeline([("preprocessor", make_preprocessor()), ("regressor", regressor)])


def main():
    data = load_data("train")
    folds = []
    baseline_scores = []
    for i, start in enumerate(FOLDS, 1):
        Xtr, ytr = make_training_data(data, start)
        Xva, yva, target, history = create_window(data, start)
        base = baseline_7d(target, history, start)
        b = regression_metrics(yva, base)["rmse"]
        baseline_scores.append(b)
        folds.append((Xtr, ytr, Xva, yva))
        print(f"Fold {i} ({start.date()}): Train={len(ytr)}, Valid={len(yva)}, Baseline RMSE={b:.2f}", flush=True)

    comparison = {}
    for name, factory in model_candidates().items():
        try:
            scores = []
            for Xtr, ytr, Xva, yva in folds:
                pipe = new_pipeline(factory())
                pipe.fit(Xtr, ytr)
                scores.append(regression_metrics(yva, pipe.predict(Xva))["rmse"])
            comparison[name] = {"fold_rmse": scores, "mean_rmse": float(np.mean(scores))}
            print(f"{name}: RMSE={comparison[name]['mean_rmse']:.2f}", flush=True)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            # Preserve failure reason, never silently report a successful result.
            comparison[name] = {"mean_rmse": None, "error": str(exc)}
            print(f"{name}: Failed: {exc}", flush=True)

    valid = {name: row for name, row in comparison.items() if row["mean_rmse"] is not None}
    if not valid:
        raise RuntimeError("All candidate models failed; inspect comparison output")
    selected = min(valid, key=lambda name: valid[name]["mean_rmse"])
    X, y = make_training_data(data, TEST_START)
    best = new_pipeline(model_candidates()[selected]())
    best.fit(X, y)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL)
    report = {
        "status": "trained", "seed": SEED, "stores": STORES, "families": FAMILIES,
        "n_train_window_samples": int(len(y)), "n_folds": len(FOLDS),
        "fold_starts": [str(s.date()) for s in FOLDS], "horizon_days": HORIZON,
        "cv_results": comparison, "baseline_cv_rmse": baseline_scores,
        "baseline_cv_mean_rmse": float(np.mean(baseline_scores)),
        "selected_model": selected, "selected_cv_rmse": valid[selected]["mean_rmse"],
        "test": None,
        "disclosure": "Internal Test was reviewed during earlier Lab2 experiments; any evaluation is retrospective.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MODEL SELECTED ===")
    print(f"Model: {selected} | CV RMSE: {valid[selected]['mean_rmse']:.2f}")
    print(f"7-day Baseline CV RMSE: {np.mean(baseline_scores):.2f}")
    print("[OK] Model:", MODEL)
    print("[OK] Report:", REPORT)


if __name__ == "__main__":
    main()
