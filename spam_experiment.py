"""spam_experiment.py: MỘT FILE DUY NHẤT cho phần mô hình hóa của Project 1 (phân loại spam).

Không cần cấu trúc repo. Chỉ cần: Python 3.9+, và các thư viện
    pip install pandas scikit-learn matplotlib joblib

CÁCH DÙNG
---------
1) Chạy toàn bộ thí nghiệm (cần file train.csv và test.csv có cột 'text' và 'label'):

       python spam_experiment.py --train train.csv --test test.csv

   Nếu không truyền --train/--test, file sẽ tự tìm 'train.csv', 'test.csv' trong thư mục hiện
   tại và trong data/processed/project1_spam/ (nếu bạn chạy trong repo của nhóm).

2) Dự đoán email mới (dùng mô hình vừa lưu):

       python spam_experiment.py --predict-text "WIN a FREE prize now!!!"
       python spam_experiment.py --predict-file email.txt

Kết quả nằm trong thư mục ket_qua_spam/ (đổi bằng --out):
    model_results.md, error_analysis.md, 04_confusion_matrices.png, 05_roc_curves.png,
    spam_model.joblib

Nguyên tắc: chọn mô hình và siêu tham số CHỈ bằng cross-validation trên tập train.
Tập test chỉ dùng một lần ở cuối để báo cáo (tránh rò rỉ dữ liệu).

Lưu ý: mô hình lưu bằng joblib chứa hàm clean_text của file này, nên hãy dự đoán bằng CHÍNH
file này (không import sang chỗ khác).
"""
import argparse
import re
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

try:  # tránh lỗi in tiếng Việt trên một số terminal Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

SEED = 42
_HTML = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9\s$!]")  # giữ $ và ! vì hay gặp ở spam


# ----------------------------------------------------------------------------- dữ liệu
def clean_text(text: str) -> str:
    """Chữ thường, bỏ thẻ HTML và ký tự thừa (có thể thay bằng clean_text của B, xem --team-clean)."""
    text = _HTML.sub(" ", str(text).lower())
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_file(name: str, given: str | None) -> Path:
    if given:
        p = Path(given)
        if not p.is_file():
            sys.exit(f"Không tìm thấy file: {p}")
        return p
    here = Path.cwd()
    for c in [here / name, here / "data" / "processed" / "project1_spam" / name,
              *(a / "data" / "processed" / "project1_spam" / name for a in here.parents)]:
        if c.is_file():
            return c
    sys.exit(f"Không tìm thấy {name}. Hãy truyền đường dẫn bằng --train / --test.")


def load_split(path: Path):
    df = pd.read_csv(path)
    text_col = "text" if "text" in df.columns else df.select_dtypes("object").columns[0]
    label_col = "label" if "label" in df.columns else df.columns[-1]
    y = df[label_col]
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype(str).str.strip().str.lower().map({"spam": 1, "ham": 0})
    ok = df[text_col].notna() & y.notna()
    return df.loc[ok, text_col].astype(str), y[ok].astype(int)


# ----------------------------------------------------------------------------- mô hình
def make_pipeline(clf, preprocessor=clean_text) -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(stop_words="english", preprocessor=preprocessor)),
                     ("clf", clf)])


def model_zoo():
    """(mô hình mặc định, lưới tham số để tinh chỉnh)."""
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
    s = score_vector(model, X)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, s) if s is not None else float("nan")}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def one_line(text: str, n: int = 220) -> str:
    return " ".join(text.split())[:n]


# ----------------------------------------------------------------------------- dự đoán
def predict_email(text: str, model_path: Path) -> dict:
    model = joblib.load(model_path)
    label = int(model.predict([text])[0])
    score = None
    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba([text])[0][1])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function([text])[0])
    return {"label": "spam" if label == 1 else "not spam", "score": score}


# ----------------------------------------------------------------------------- chạy thí nghiệm
def run(args) -> None:
    out = Path(args.out)
    figs = out
    out.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split(find_file("train.csv", args.train))
    X_test, y_test = load_split(find_file("test.csv", args.test))

    pre = clean_text
    if args.team_clean:
        try:
            from project1_spam.preprocess import clean_text as team_clean  # chỉ chạy trong repo
            pre = team_clean
        except Exception as e:  # noqa: BLE001
            sys.exit(f"--team-clean cần chạy trong repo của nhóm ({e}). Bỏ cờ này để dùng bản có sẵn.")
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | spam train: {y_train.mean():.1%}")

    base_rows, tuned_rows, tuned_models = [], [], {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, (clf, grid) in model_zoo().items():
        base = make_pipeline(clf, pre).fit(X_train, y_train)
        base_rows.append({"model": name, **evaluate(base, X_test, y_test)})
        gs = GridSearchCV(make_pipeline(clf, pre), grid, cv=cv, scoring="f1", n_jobs=-1)
        gs.fit(X_train, y_train)
        tuned_models[name] = gs.best_estimator_
        tuned_rows.append({"model": name, "cv_f1": gs.best_score_,
                           **evaluate(gs.best_estimator_, X_test, y_test),
                           "best_params": str(gs.best_params_)})
        print(f"  {name}: CV F1 = {gs.best_score_:.4f} | {gs.best_params_}")

    base_df, tuned_df = pd.DataFrame(base_rows), pd.DataFrame(tuned_rows)
    best_name = tuned_df.sort_values("cv_f1", ascending=False).iloc[0]["model"]  # chọn theo CV
    best = tuned_models[best_name]
    cvr = cross_validate(clone(best), X_train, y_train, cv=cv,
                         scoring=["precision", "recall", "f1"], n_jobs=-1)
    cv_txt = ", ".join(f"{m} = {cvr['test_' + m].mean():.4f} ± {cvr['test_' + m].std():.4f}"
                       for m in ("precision", "recall", "f1"))

    # hình 1: ma trận nhầm lẫn
    fig, axes = plt.subplots(1, len(tuned_models), figsize=(4.2 * len(tuned_models), 4))
    for ax, (name, m) in zip(np.atleast_1d(axes), tuned_models.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_test, m.predict(X_test)),
                               display_labels=["ham", "spam"]).plot(ax=ax, colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(figs / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # hình 2: ROC
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, m in tuned_models.items():
        s = score_vector(m, X_test)
        if s is not None:
            fpr, tpr, _ = roc_curve(y_test, s)
            ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="FPR", ylabel="TPR (Recall)", title="ROC (tập test)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "05_roc_curves.png", dpi=150)
    plt.close(fig)

    # từ ảnh hưởng nhiều nhất
    top_words = ""
    clf = best.named_steps["clf"]
    names = np.array(best.named_steps["tfidf"].get_feature_names_out())
    if hasattr(clf, "coef_"):
        co = clf.coef_[0]
        top_words = ("\n## Từ đẩy mạnh về spam / ham\n\n"
                     f"- **Spam:** {', '.join(names[np.argsort(co)[-15:][::-1]])}\n"
                     f"- **Ham:** {', '.join(names[np.argsort(co)[:15]])}\n")

    # phân tích lỗi
    pred = best.predict(X_test)
    err = pd.DataFrame({"text": X_test.values, "y": y_test.values, "pred": pred})
    s = score_vector(best, X_test)
    err["score"] = s if s is not None else np.nan
    fp = err[(err.y == 0) & (err.pred == 1)]
    fn = err[(err.y == 1) & (err.pred == 0)]
    lines = [f"# Phân tích lỗi (mô hình: {best_name})\n",
             f"- Tổng mẫu test: {len(err)} | FP (ham bị nhầm thành spam): {len(fp)} | "
             f"FN (spam bị lọt): {len(fn)}\n",
             "Gợi ý khi viết báo cáo: xem các lỗi này có điểm chung gì "
             "(độ dài, ngôn ngữ, email ngắn, spam trá hình thành ham...).\n"]
    for title, d in (("FN: spam bị lọt", fn), ("FP: ham bị nhầm thành spam", fp)):
        lines.append(f"\n## {title} ({len(d)})\n")
        for _, r in d.head(args.n_errors).iterrows():
            lines.append(f"- (điểm {r.score:.2f}) {one_line(r.text)}")
    (out / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    # tóm tắt tự động
    n_spam, n_ham = int((y_test == 1).sum()), int((y_test == 0).sum())
    b0 = base_df.set_index("model").loc[best_name]
    b1 = tuned_df.set_index("model").loc[best_name]
    top_test = tuned_df.sort_values("f1", ascending=False).iloc[0]["model"]
    summary = "\n".join([
        f"- Chọn **{best_name}** vì có F1 cross-validation cao nhất trên tập train "
        f"({tuned_df.set_index('model').loc[best_name, 'cv_f1']:.4f}).",
        f"- Trên tập test: Precision = {b1.precision:.4f}, Recall = {b1.recall:.4f}, F1 = {b1.f1:.4f}.",
        f"- **Spam bị bỏ sót:** {len(fn)}/{n_spam} email spam ({len(fn) / max(n_spam, 1):.1%}).",
        f"- **Ham bị chặn nhầm:** {len(fp)}/{n_ham} email thường ({len(fp) / max(n_ham, 1):.1%}).",
        f"- Tinh chỉnh đổi F1 test của {best_name} từ {b0.f1:.4f} thành {b1.f1:.4f} "
        f"({b1.f1 - b0.f1:+.4f}).",
        (f"- Lưu ý: mô hình có F1 test cao nhất lại là **{top_test}**, khác mô hình được chọn. "
         "Vẫn giữ lựa chọn theo cross-validation vì chọn theo điểm test sẽ bị lạc quan "
         "(đã nhìn tập test để quyết định)." if top_test != best_name else
         "- Mô hình được chọn theo cross-validation cũng là mô hình có F1 test cao nhất."),
        "- Hạn chế cần nêu: (1) TF-IDF chỉ đếm từ, không hiểu ngữ cảnh; (2) dữ liệu chỉ vài "
        "nghìn email và cũ (2002-2005), spam hiện nay có thể khác; (3) lớp spam ít hơn ham; "
        "(4) tập test nhỏ nên chênh lệch vài email đã làm đổi điểm; (5) chưa thử mô hình sâu hơn.",
    ])
    rep = classification_report(y_test, pred, target_names=["ham", "spam"], digits=4)
    md = ["# Kết quả Project 1: Spam\n",
          f"Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu | tỉ lệ spam (train): {y_train.mean():.1%}\n",
          "## 1. Trước khi tinh chỉnh (tham số mặc định, đo trên tập test)\n", md_table(base_df),
          "\n## 2. Sau khi tinh chỉnh (GridSearchCV 5-fold, tối ưu F1 trên tập train)\n",
          md_table(tuned_df.drop(columns=["best_params"])), "\n### Tham số tốt nhất\n"]
    md += [f"- **{r.model}**: `{r.best_params}`" for r in tuned_df.itertuples()]
    md += [f"\n## 3. Mô hình được chọn: **{best_name}**\n",
           "Chọn theo điểm F1 cross-validation trên tập train (không nhìn tập test).\n",
           f"Cross-validation 5-fold trên train: {cv_txt}\n",
           "```\n" + rep + "```\n", top_words,
           "\n## 4. Hình\n\n- `04_confusion_matrices.png`\n- `05_roc_curves.png`\n",
           "\n## 5. Tóm tắt tự động để viết nhận xét\n", summary,
           "\n## 6. Gợi ý nhận xét cho báo cáo\n",
           "- So sánh Precision và Recall: spam bị lọt (FN) hay ham bị chặn nhầm (FP) nhiều hơn?",
           "- Tinh chỉnh cải thiện được bao nhiêu F1 so với mặc định, mô hình nào cải thiện nhiều nhất?",
           "- Vì sao Naive Bayes mặc định có thể có Recall rất thấp "
           "(mất cân bằng lớp, alpha mặc định = 1 làm mượt quá mức)?",
           "- Xem `error_analysis.md` để nêu ví dụ lỗi điển hình và hạn chế của dữ liệu."]
    (out / "model_results.md").write_text("\n".join(md), encoding="utf-8")

    model_path = out / "spam_model.joblib"
    joblib.dump(best, model_path)

    print("\n=== Trước khi tinh chỉnh ===\n" + base_df.round(4).to_string(index=False))
    print("\n=== Sau khi tinh chỉnh ===\n" + tuned_df.drop(columns=["best_params"]).round(4).to_string(index=False))
    print(f"\nMô hình chọn theo CV: {best_name}")
    print(f"Đã ghi vào thư mục: {out.resolve()}")
    print(f"Thử dự đoán: python {Path(__file__).name} --predict-text \"Free prize, click now!!!\"")


def main() -> None:
    ap = argparse.ArgumentParser(description="Project 1 (spam): thí nghiệm mô hình trong một file.")
    ap.add_argument("--train")
    ap.add_argument("--test")
    ap.add_argument("--out", default="ket_qua_spam", help="thư mục ghi kết quả")
    ap.add_argument("--team-clean", action="store_true",
                    help="dùng clean_text của B (chỉ khi chạy trong repo của nhóm)")
    ap.add_argument("--n-errors", type=int, default=8, help="số ví dụ lỗi mỗi loại")
    ap.add_argument("--predict-text", help="dự đoán một đoạn văn bản bằng mô hình đã lưu")
    ap.add_argument("--predict-file", help="dự đoán nội dung một file văn bản")
    ap.add_argument("--model", help="đường dẫn mô hình .joblib (mặc định: <out>/spam_model.joblib)")
    args = ap.parse_args()

    if args.predict_text or args.predict_file:
        mp = Path(args.model) if args.model else Path(args.out) / "spam_model.joblib"
        if not mp.is_file():
            sys.exit(f"Chưa có mô hình {mp}. Hãy chạy thí nghiệm trước (không kèm --predict-*).")
        text = args.predict_text or Path(args.predict_file).read_text(encoding="utf-8", errors="ignore")
        print(predict_email(text, mp))
        return
    run(args)


if __name__ == "__main__":
    main()
