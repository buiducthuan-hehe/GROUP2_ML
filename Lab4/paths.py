from pathlib import Path
ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw'
PROCESSED = ROOT / 'data/processed'
MODELS = ROOT / 'model/saved_models'
REPORT = ROOT / 'report'
RESULT = REPORT / 'eval_result'
IMAGES = ROOT / 'images/output'
def setup():
    for path in (RAW, PROCESSED, MODELS, RESULT, IMAGES):
        path.mkdir(parents=True, exist_ok=True)
