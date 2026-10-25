"""Dự đoán bằng chính mô hình được chọn ở luồng huấn luyện thống nhất.

Chạy từ gốc repo:
    python -m project1_spam.predict --text "WIN a FREE prize now"

Chỉ mở model joblib do nhóm tự train (KHÔNG load model tải từ nguồn lạ).
"""
import argparse
from pathlib import Path

from spam_experiment import DEFAULT_MODEL, predict_email as predict_details

MODEL_PATH = DEFAULT_MODEL


def predict_email(text: str, model_path=MODEL_PATH) -> str:
    """API cũ: trả 'spam' hoặc 'not spam', không xuất nội dung email."""
    result = predict_details(text, Path(model_path))
    return "spam" if result["label"] == "spam" else "not spam"


def main():
    ap = argparse.ArgumentParser(description="Thử dự đoán email mới (ví dụ giả).")
    ap.add_argument("--text", default="You won a free prize, claim it now!")
    ap.add_argument("--model", default=str(MODEL_PATH))
    args = ap.parse_args()
    result = predict_details(args.text, args.model)
    print(f"Kết quả: {result['label']} | score={result['score']}")


if __name__ == "__main__":
    main()
