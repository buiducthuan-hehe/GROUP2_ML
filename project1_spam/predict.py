"""Dùng mô hình đã lưu để dự đoán email mới."""
import joblib

from common.utils import ROOT

MODEL_PATH = ROOT / "project1_spam" / "models" / "spam_model.joblib"


def predict_email(text: str, model_path=MODEL_PATH) -> str:
    model = joblib.load(model_path)
    return "spam" if model.predict([text])[0] == 1 else "not spam"


if __name__ == "__main__":
    print(predict_email("WIN a FREE prize now!!! Click here $$$"))
