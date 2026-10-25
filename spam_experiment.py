"""Project 1 — mô hình hóa spam: LUỒNG CHUẨN của cả repo.

Chạy từ thư mục gốc GROUP2_ML (sau bước export_split):
    python -m project1_spam.train
Hoặc tương đương:
    python spam_experiment.py

Chọn thuật toán và tham số bằng 5-fold CV trên TRAIN; sau khi lựa chọn,
đánh giá trên TEST và chỉ dùng kết quả test để báo cáo. Không xuất nội dung
email gốc ra Markdown, notebook output hoặc nhật ký.

Dữ liệu và mô hình joblib phải được xem là dữ liệu tin cậy cục bộ; không tải
joblib không rõ nguồn vì joblib.load có thể thực thi mã tùy ý.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import numbers
import platform
import sys
from pathlib import Path

import joblib
import matplotlib

# CLI chỉ lưu PNG, không hiển thị cửa sổ. KHÔNG ép backend khi import trong notebook.
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common.utils import SEED
from project1_spam.data import LABEL_MAP
from project1_spam.paths import ROOT, TRAIN_CSV, TEST_CSV
from project1_spam.preprocess import clean_text, make_vectorizer

DEFAULT_OUT = ROOT / "ket_qua_spam"
DEFAULT_MODEL = DEFAULT_OUT / "spam_model.joblib"


def find_file(name: str, given: str | None) -> Path:
    """Ưu tiên đường dẫn đã chỉ rõ, nếu thiếu dùng cấu trúc GROUP2_ML."""
    if given:
        path = Path(given).expanduser()
    else:
        path = TRAIN_CSV if name == "train.csv" else TEST_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy chạy: python -m project1_spam.export_split"
        )
    return path


def load_split(path: Path):
    """Đọc Train hoặc Test đã xuất bởi B, kiểm tra dữ liệu (không âm thầm bỏ dòng)."""
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"{path}: bắt buộc có cột text và label.")
    if df[["text", "label"]].isna().any().any():
        raise ValueError(f"{path}: dữ liệu thiếu. Chạy lại bước chuẩn bị của B.")
    x = df["text"].astype(str).str.strip().reset_index(drop=True)
    if x.eq("").any() or x.map(clean_text).eq("").any():
        raise ValueError(f"{path}: có nội dung email rỗng sau làm sạch.")
    raw_labels = df["label"].astype(str).str.strip().str.lower()
    labels = raw_labels.map(LABEL_MAP)
    if labels.isna().any():
        raise ValueError(f"{path}: nhãn không hợp lệ; chỉ chấp nhận ham/spam hoặc 0/1.")
    keys = x.map(clean_text)
    if keys.duplicated().any():
        raise ValueError(f"{path}: nội dung trùng sau clean_text; chạy lại export_split.")
    return x, labels.astype(int).reset_index(drop=True)


def validate_splits(X_train, y_train, X_test, y_test, folds: int = 5) -> None:
    """Chặn một số trường hợp có thể khiến đánh giá sai lệch hoặc CV lỗi."""
    overlap = set(X_train.map(clean_text)) & set(X_test.map(clean_text))
    if overlap:
        raise ValueError(f"Train/Test trùng {len(overlap)} nội dung sau chuẩn hóa (leakage).")
    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Train và Test đều cần chứa cả hai lớp ham (0), spam (1).")
    if int(y_train.value_counts().min()) < folds:
        raise ValueError(f"Cần ít nhất {folds} mẫu mỗi lớp trong train để chạy {folds}-fold CV.")


def make_pipeline(clf) -> Pipeline:
    """CÙNG TF-IDF và clean_text của phần B cho notebook, CLI và predict."""
    return Pipeline([("tfidf", make_vectorizer()), ("clf", clf)])


def model_zoo():
    """Bốn thuật toán và lưới GridSearchCV nhất quán cho mọi điểm vào."""
    vec = {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [1, 2]}
    return {
        "naive_bayes": (MultinomialNB(), {**vec, "clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "complement_nb": (ComplementNB(), {**vec, "clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "logistic": (LogisticRegression(max_iter=2000, random_state=SEED),
                     {**vec, "clf__C": [0.1, 1, 10, 100]}),
        "svm": (LinearSVC(random_state=SEED), {**vec, "clf__C": [0.1, 1, 10]}),
    }


def score_vector(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    scores = score_vector(model, X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores) if scores is not None else float("nan"),
    }


def md_table(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    result = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in table.iterrows():
        result.append("| " + " | ".join(
            f"{float(v):.4f}" if isinstance(v, numbers.Real) and not isinstance(v, (int, np.integer))
            else str(v) for v in row
        ) + " |")
    return "\n".join(result)


def predict_email(text: str, model_path: Path | str = DEFAULT_MODEL) -> dict:
    """Chỉ load mô hình do CHÍNH nhóm tự train và lưu."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có model tại {path}. Hãy chạy train trước.")
    model = joblib.load(path)
    label = int(model.predict([text])[0])
    score = score_vector(model, [text])
    return {
        "label": "spam" if label == 1 else "ham",
        "score": None if score is None else float(score[0]),
    }


def report_top_terms(model, X_train, y_train, n: int = 12) -> str:
    """Từ phổ biến theo lớp trên TRAIN (mô tả, không phải lý giải nhân quả)."""
    vec = model.named_steps["tfidf"]
    matrix = vec.transform(X_train)
    values = y_train.to_numpy()
    ham = np.asarray(matrix[values == 0].mean(axis=0)).ravel()
    spam = np.asarray(matrix[values == 1].mean(axis=0)).ravel()
    delta = spam - ham
    words = np.array(vec.get_feature_names_out())
    return ("\n## Từ TF-IDF phân biệt hai lớp (đo trên tập train)\n\n"
            f"- **Nghiêng về spam:** {', '.join(words[np.argsort(delta)[-n:][::-1]])}\n"
            f"- **Nghiêng về ham:** {', '.join(words[np.argsort(delta)[:n]])}\n"
            "\n*Các từ này có thể phản ánh dấu vết nguồn dữ liệu, chưa chứng minh quan hệ nhân quả.*\n")


def run(args):
    """Huấn luyện/tinh chỉnh, khóa lựa chọn theo CV, xuất đánh giá và artifact."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split(find_file("train.csv", args.train))
    X_test, y_test = load_split(find_file("test.csv", args.test))
    validate_splits(X_train, y_train, X_test, y_test)
    jobs = int(getattr(args, "jobs", 1))
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Spam train: {y_train.mean():.1%}")

    # Quyết định mô hình chỉ dùng TRAIN: baseline CV, GridSearchCV trên TRAIN.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baseline_rows, tuned_cv_rows, fitted = [], [], {}
    for name, (clf, grid) in model_zoo().items():
        baseline = cross_validate(make_pipeline(clone(clf)), X_train, y_train,
                                  cv=cv, scoring="f1", n_jobs=jobs)
        baseline_rows.append({"model": name, "baseline_cv_f1": float(baseline["test_score"].mean())})
        gs = GridSearchCV(make_pipeline(clone(clf)), grid, cv=cv, scoring="f1",
                          n_jobs=jobs, refit=True)
        gs.fit(X_train, y_train)
        fitted[name] = gs.best_estimator_
        tuned_cv_rows.append({"model": name, "cv_f1": float(gs.best_score_),
                              "best_params": str(gs.best_params_)})
        print(f"{name}: CV F1={gs.best_score_:.4f}, params={gs.best_params_}")

    cv_results = pd.DataFrame(tuned_cv_rows)
    # Tie-break theo tên để cố định thứ tự khi F1 bằng nhau.
    best_name = cv_results.sort_values(["cv_f1", "model"], ascending=[False, True]).iloc[0]["model"]
    best = fitted[best_name]
    print(f"CHỌN mô hình theo CV train: {best_name}")

    # Không thay đổi best_name sau khi xem kết quả TEST.
    test_rows, default_test_rows = [], []
    for name, (clf, _grid) in model_zoo().items():
        base_model = make_pipeline(clone(clf)).fit(X_train, y_train)
        default_test_rows.append({"model": name, **evaluate(base_model, X_test, y_test)})
        test_rows.append({"model": name, **evaluate(fitted[name], X_test, y_test)})
    baseline_df = pd.DataFrame(baseline_rows)
    tuned_df = cv_results.drop(columns=["best_params"]).merge(pd.DataFrame(test_rows), on="model")
    baseline_test_df = pd.DataFrame(default_test_rows)

    # Confusion matrix tất cả mô hình đã tune — chỉ để báo cáo, KHÔNG dùng chọn model.
    fig, axes = plt.subplots(1, len(fitted), figsize=(4.2 * len(fitted), 4))
    for ax, (name, model) in zip(np.atleast_1d(axes), fitted.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]),
                               display_labels=["ham", "spam"]).plot(ax=ax, colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, model in fitted.items():
        scores = score_vector(model, X_test)
        if scores is not None:
            fpr, tpr, _ = roc_curve(y_test, scores)
            ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, scores):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC — Test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "05_roc_curves.png", dpi=150)
    plt.close(fig)

    pred = best.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    words = X_test.astype(str).str.split().str.len()
    lengths = [
        ("FN (spam lọt)", (y_test == 1) & (pred == 0)),
        ("FP (ham chặn nhầm)", (y_test == 0) & (pred == 1)),
    ]
    # Chỉ có số liệu tổng hợp; KHÔNG đưa email thô/địa chỉ/đoạn trích vào báo cáo.
    error_lines = [f"# Phân tích lỗi — {best_name}\n",
                   f"- Tập test: {len(y_test)}; TN={tn}, FP={fp}, FN={fn}, TP={tp}.",
                   "- FN: thư rác bị lọt; FP: thư bình thường bị chặn nhầm.",
                   "- Báo cáo không chứa nội dung email/địa chỉ cá nhân."]
    for title, mask in lengths:
        w = words[mask]
        error_lines.append(f"- **{title}**: {int(mask.sum())} mẫu; " +
                           (f"độ dài trung vị {float(w.median()):.1f} từ."
                            if len(w) else "không có mẫu lỗi."))
    (out / "error_analysis.md").write_text("\n".join(error_lines) + "\n", encoding="utf-8")

    summary = tuned_df.set_index("model").loc[best_name]
    base = baseline_test_df.set_index("model").loc[best_name]
    selected_params = cv_results.set_index("model").loc[best_name, "best_params"]
    test_report = classification_report(y_test, pred, labels=[0, 1],
                                        target_names=["ham", "spam"], digits=4, zero_division=0)
    report = [
        "# Kết quả thực nghiệm Project 1 — Email Spam\n",
        f"- Train: {len(X_train)}; Test: {len(X_test)}; spam trong Train: {y_train.mean():.2%}.",
        "- Chia 80/20 bằng stratify, seed 42. TF-IDF nằm trong Pipeline ở từng fold.",
        "- **Chỉ dùng F1 5-fold CV trên train để chọn mô hình**. Đánh giá các mô hình khác "
        "trên test chỉ nhằm minh họa, không đổi lựa chọn cuối.\n",
        "## 1. Baseline — CV F1 trên train\n", md_table(baseline_df),
        "\n## 2. Baseline — kết quả test (tham khảo, không dùng chọn model)\n",
        md_table(baseline_test_df),
        "\n## 3. Sau GridSearchCV — kết quả test và CV train\n", md_table(tuned_df),
        "\n### Tham số được chọn qua 5-fold CV\n",
        *[f"- **{r.model}**: `{r.best_params}`" for r in cv_results.itertuples()],
        f"\n## 4. Mô hình cuối: **{best_name}**\n",
        f"- CV F1 = **{summary.cv_f1:.4f}** (train).",
        f"- Test: Accuracy={summary.accuracy:.4f}, Precision={summary.precision:.4f}, "
        f"Recall={summary.recall:.4f}, F1={summary.f1:.4f}.",
        f"- FN={fn} / {int((y_test == 1).sum())} spam; "
        f"FP={fp} / {int((y_test == 0).sum())} ham.",
        f"- Đổi F1 Test sau tune so với baseline {best_name}: "
        f"{base.f1:.4f} → {summary.f1:.4f} ({summary.f1-base.f1:+.4f}).",
        f"- Tham số tốt nhất: `{selected_params}`.\n",
        "```text\n" + test_report + "```\n", report_top_terms(best, X_train, y_train),
        "\n## 5. Hình và phân tích lỗi\n",
        "- `04_confusion_matrices.png` — Confusion Matrix từng thuật toán.",
        "- `05_roc_curves.png` — ROC/AUC từng thuật toán.",
        "- `error_analysis.md` — FP/FN tổng hợp, không có nội dung email.\n",
        "## 6. Hạn chế và hướng cải tiến\n",
        "- Dữ liệu SpamAssassin lịch sử, ham từ easy_ham; kết quả chưa phản ánh email hiện đại.",
        "- Tập spam nhỏ hơn ham; độ chính xác riêng không đủ đánh giá.",
        "- Có thể còn gần-trùng (near-duplicate), tín hiệu nguồn dữ liệu hoặc khác biệt ngôn ngữ.",
        "- GridSearchCV chọn tham số bằng CV rồi báo cáo CV tốt nhất — chưa dùng nested CV.",
        "- Cần kiểm tra dữ liệu độc lập/khác thời kỳ để đánh giá mức tổng quát thực tế.",
    ]
    (out / "model_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    model_path = Path(getattr(args, "model", None) or (out / "spam_model.joblib"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, model_path)
    # Manifest chỉ chứa checksum/phiên bản/chỉ số, không lưu email gốc.
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {
        "seed": SEED,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_sha256": digest(find_file("train.csv", args.train)),
        "test_sha256": digest(find_file("test.csv", args.test)),
        "selected_model": str(best_name),
        "selection_rule": "highest 5fold CV F1 on train",
        "cv_f1": float(summary.cv_f1), "test_f1": float(summary.f1),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "model_file": model_path.name,
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Chọn theo CV: {best_name}. Đã ghi báo cáo vào: {out.resolve()}")
    print(f"Đã lưu mô hình: {model_path.resolve()}")
    return best_name, best, tuned_df


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Project 1: Spam — mô hình hóa + đánh giá")
    parser.add_argument("--train", help="train.csv của phần B")
    parser.add_argument("--test", help="test.csv của phần B")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="thư mục báo cáo và model")
    parser.add_argument("--jobs", type=int, default=1, help="số tiến trình CV; mặc định 1")
    parser.add_argument("--model", help="model path tùy chọn; mặc định <out>/spam_model.joblib")
    parser.add_argument("--predict-text", help="văn bản minh họa cần dự đoán")
    parser.add_argument("--predict-file", help="file văn bản cần dự đoán")
    args = parser.parse_args(argv)
    if args.predict_text is not None or args.predict_file:
        if args.predict_text is not None and args.predict_file:
            parser.error("Chỉ chọn một trong --predict-text hoặc --predict-file.")
        model_path = Path(args.model or (Path(args.out) / "spam_model.joblib"))
        text = (args.predict_text if args.predict_text is not None else
                Path(args.predict_file).read_text(encoding="utf-8", errors="replace"))
        print(predict_email(text, model_path))
        return
    run(args)


if __name__ == "__main__":
    main()
