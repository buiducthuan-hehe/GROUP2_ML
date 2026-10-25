"""Cửa vào huấn luyện Project 1, dùng DUY NHẤT lõi spam_experiment.py.

Chuẩn (sau khi chạy export_split):
    python -m project1_spam.train

Tương thích lệnh cũ (tự chia CSV gốc bằng hàm của B):
    python -m project1_spam.train --data data/raw/project1_spam/spam.csv --tune

Cả hai đều chọn mô hình bằng Cross-Validation trên train, không chọn theo F1 test.
"""
import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from spam_experiment import main as modeling_main, make_pipeline, model_zoo, run
from project1_spam.data import load_data, split_data

# Giữ API cũ cho tests/test_smoke.py và notebook legacy.
MODELS = {name: clf for name, (clf, _grid) in model_zoo().items()}
PARAM_GRIDS = {name: grid for name, (_clf, grid) in model_zoo().items()}
build_pipeline = make_pipeline


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--data" not in args:
        return modeling_main(args)

    parser = argparse.ArgumentParser(description="Legacy --data; nên dùng export_split + train")
    parser.add_argument("--data", required=True)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--tune", action="store_true", help="tương thích: GridSearchCV luôn được bật")
    parser.add_argument("--out", default="ket_qua_spam")
    parser.add_argument("--jobs", type=int, default=1)
    known = parser.parse_args(args)
    df = load_data(known.data, known.text_col, known.label_col)
    X_train, X_test, y_train, y_test = split_data(df)
    print("Ghi chú: --data là lệnh cũ; mô hình hóa vẫn dùng cùng CV và GridSearchCV chuẩn.")
    with tempfile.TemporaryDirectory(prefix="group2_spam_split_") as tmp:
        train_file, test_file = Path(tmp) / "train.csv", Path(tmp) / "test.csv"
        pd.DataFrame({"text": X_train.to_numpy(), "label": y_train.to_numpy()}).to_csv(train_file, index=False)
        pd.DataFrame({"text": X_test.to_numpy(), "label": y_test.to_numpy()}).to_csv(test_file, index=False)
        return run(SimpleNamespace(train=str(train_file), test=str(test_file),
                                   out=known.out, jobs=known.jobs, model=None))


if __name__ == "__main__":
    main()
