"""All Lab 2 output and input paths in one place."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "data_annotation"
RAW = ROOT / "data" / "raw_data"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "report" / "eval_result"
FIGURES = ROOT / "report" / "figures"
MODEL = ROOT / "model" / "saved_models" / "sales_model.joblib"
REPORT = RESULTS / "lab2_results.json"
PREDICTIONS = RESULTS / "test_predictions.csv"
