"""Tạo báo cáo HTML EDA ngoại tuyến cho GROUP2_ML / Lab1.

Chạy từ gốc repository:
    python -m Lab1.scripts.generate_data_report
    python -m Lab1.scripts.generate_data_report --output Lab1/report/data.html

Chế độ mẫu (chỉ để xem thiết kế, KHÔNG phải kết quả đọc CSV hiện tại):
    python generate_data_report.py --snapshot --output data.html

Không ghi nguyên văn email, không gửi dữ liệu ra Internet.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path
from statistics import mean, median
import math
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


LABELS = {"ham": 0, "spam": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1}
COLOR_HAM = "#29c6b9"
COLOR_SPAM = "#f4ac65"


def nformat(v):
    if v is None:
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", ".")
    if isinstance(v, float):
        return f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return escape(str(v))


def pct(n, total):
    return 100 * n / total if total else 0.0


def human_pct(n, total):
    return f"{pct(n, total):.2f}%".replace(".", ",")


def normalize_df(path: Path, dataset_name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {dataset_name}: {path}")
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{dataset_name} cần cột text,label; đang có: {df.columns.tolist()}")
    df = df[["text", "label"]].copy()
    missing_text = int(df["text"].isna().sum())
    missing_label = int(df["label"].isna().sum())
    blank_text = int(df["text"].fillna("").astype(str).str.strip().eq("").sum())
    raw_labels = df["label"].astype(str).str.strip().str.lower()
    df["_label"] = raw_labels.map(LABELS)
    invalid = int(df["label"].notna().sum() - df["_label"].notna().sum())
    if invalid:
        raise ValueError(f"{dataset_name}: có {invalid} nhãn không hợp lệ. Chỉ dùng ham/spam, 0/1.")
    if missing_text or missing_label or blank_text:
        raise ValueError(f"{dataset_name}: có dữ liệu thiếu/rỗng (text NA={missing_text}, nhãn NA={missing_label}, text rỗng={blank_text}). Hãy kiểm tra dữ liệu đã chuẩn bị.")
    df["label"] = df["_label"].astype(int)
    df = df.drop(columns=["_label"])
    return df, {"missing_text": missing_text, "missing_label": missing_label, "blank_text": blank_text, "invalid": invalid}


def label_counts(df):
    s = df["label"].value_counts()
    return {"ham": int(s.get(0, 0)), "spam": int(s.get(1, 0))}


def stats_length(df):
    d = {}
    for lab, key in [(0, "ham"), (1, "spam")]:
        series = df.loc[df["label"] == lab, "text"].astype(str)
        words = series.str.split().str.len()
        chars = series.str.len()
        d[key] = {"n": len(series), "mean_words": float(words.mean()) if len(series) else 0,
                  "median_words": float(words.median()) if len(series) else 0,
                  "p90_words": float(words.quantile(.9)) if len(series) else 0,
                  "mean_chars": float(chars.mean()) if len(series) else 0,
                  "median_chars": float(chars.median()) if len(series) else 0,
                  "word_values": words.to_numpy(dtype=float)}
    return d


def top_terms(df, clean_text):
    result = {}
    for label, key in [(0, "ham"), (1, "spam")]:
        texts = df.loc[df["label"] == label, "text"].astype(str).tolist()
        if not texts:
            result[key] = []
            continue
        # Chỉ hiển thị từ xuất hiện trong >= 5 email và chỉ thống kê trên tập Train.
        # Lọc mẫu từ tiếng Anh (bộ corpus SpamAssassin); không tiết lộ nguyên văn email.
        vec = CountVectorizer(preprocessor=clean_text, stop_words="english",
                              token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=min(5, max(2, len(texts)//20)),
                              max_features=5000)
        try:
            matrix = vec.fit_transform(texts)
            counts = np.asarray(matrix.sum(axis=0)).ravel()
            order = np.argsort(counts)[-12:][::-1]
            names = vec.get_feature_names_out()
            result[key] = [(str(names[i]), int(counts[i])) for i in order if counts[i] > 0]
        except ValueError:
            result[key] = []
    return result


def hist_values(length_stats):
    vals = np.concatenate([length_stats["ham"]["word_values"], length_stats["spam"]["word_values"]])
    if not len(vals):
        return None
    cutoff = max(20, int(np.quantile(vals, .95)))
    edges = np.linspace(0, cutoff, 13)
    series = {}
    for key in ["ham", "spam"]:
        clipped = np.minimum(length_stats[key]["word_values"], cutoff - 0.000001)
        counts, _ = np.histogram(clipped, bins=edges)
        series[key] = [int(x) for x in counts]
    return {"cutoff": cutoff, "edges": [round(x) for x in edges], "series": series}


def load_live(raw_arg=None, train_arg=None, test_arg=None):
    try:
        from Lab1.paths import SPAM_CSV, TRAIN_CSV, TEST_CSV
        from Lab1.data.scripts.data_preprocessing import clean_text
        from Lab1.config import SEED, TEST_SIZE, CV_FOLDS
    except ImportError as exc:
        raise RuntimeError("Hãy lưu file này vào Lab1/scripts/generate_data_report.py và chạy từ gốc GROUP2_ML: python -m Lab1.scripts.generate_data_report") from exc

    raw_path = Path(raw_arg) if raw_arg else Path(SPAM_CSV)
    train_path = Path(train_arg) if train_arg else Path(TRAIN_CSV)
    test_path = Path(test_arg) if test_arg else Path(TEST_CSV)

    train, issues_train = normalize_df(train_path, "TRAIN")
    test, issues_test = normalize_df(test_path, "TEST")
    if not set(train["label"]).issubset({0, 1}) or not set(test["label"]).issubset({0, 1}):
        raise ValueError("Nhãn Train/Test phải là 0 hoặc 1")
    # Dùng đúng clean_text trong pipeline để phát hiện trùng nội dung sau chuẩn hóa.
    tk = train["text"].astype(str).map(clean_text)
    vk = test["text"].astype(str).map(clean_text)
    internal_train_dup = int(tk.duplicated().sum())
    internal_test_dup = int(vk.duplicated().sum())
    overlap = len(set(tk) & set(vk))
    conflicts = pd.concat([pd.DataFrame({"k": tk, "y": train["label"]}), pd.DataFrame({"k": vk, "y": test["label"]})]).groupby("k")["y"].nunique()
    conflict_count = int((conflicts > 1).sum())

    raw = None
    raw_summary = None
    if raw_path.is_file():
        raw_csv = pd.read_csv(raw_path)
        if {"text", "label"}.issubset(raw_csv.columns):
            raw_csv = raw_csv[["text", "label"]].copy()
            mapped = raw_csv["label"].astype(str).str.strip().str.lower().map(LABELS)
            safe_text = raw_csv["text"].fillna("").astype(str).str.strip()
            valid = mapped.notna() & safe_text.ne("")
            raw = raw_csv.loc[valid].copy()
            raw["label"] = mapped[valid].astype(int)
            keys = safe_text[valid].map(clean_text)
            raw_summary = {
                "rows": len(raw_csv), "valid_rows": len(raw), "ham": int((raw["label"] == 0).sum()),
                "spam": int((raw["label"] == 1).sum()),
                "missing_text": int(raw_csv["text"].isna().sum()),
                "missing_label": int(raw_csv["label"].isna().sum()),
                "blank_text": int(safe_text.eq("").sum()),
                "invalid_label": int((mapped.isna() & raw_csv["label"].notna()).sum()),
                "duplicates": int(keys.duplicated().sum()),
                "remaining_after_split": len(train) + len(test),
            }
    return {
        "mode": "live", "train": label_counts(train), "test": label_counts(test),
        "raw": raw_summary, "lengths": stats_length(train), "hist": hist_values(stats_length(train)),
        "terms": top_terms(train, clean_text), "overlap": overlap,
        "internal_train_dup": internal_train_dup, "internal_test_dup": internal_test_dup,
        "conflicts": conflict_count, "invalid_train": issues_train, "invalid_test": issues_test,
        "seed": SEED, "cv": CV_FOLDS, "test_size": TEST_SIZE,
        "paths": {"raw": raw_path.name, "train": train_path.name, "test": test_path.name},
    }


def load_snapshot():
    # Chỉ dùng để XEM MẪU khi chưa có CSV trong môi trường ChatGPT.
    # Các số bên dưới được chép từ kết quả/ảnh mà người dùng đã cung cấp, không phải tái tính.
    return {
        "mode": "snapshot", "train": {"ham": 1977, "spam": 349},
        "test": {"ham": 495, "spam": 87},
        "raw": {"rows": 2996, "valid_rows": 2996, "ham": 2500, "spam": 496,
                "missing_text": None, "missing_label": None, "blank_text": None,
                "invalid_label": None, "duplicates": 88, "remaining_after_split": 2908},
        "lengths": {
            "ham": {"n": 1977, "mean_words": 219.6, "median_words": 122.0,
                    "p90_words": None, "mean_chars": 1438.5, "median_chars": 837.0},
            "spam": {"n": 349, "mean_words": 346.2, "median_words": 158.0,
                     "p90_words": None, "mean_chars": 2537.9, "median_chars": 1122.0},
        },
        "hist": None, "terms": {"ham": [], "spam": []}, "overlap": 0,
        "internal_train_dup": None, "internal_test_dup": None, "conflicts": None,
        "invalid_train": None, "invalid_test": None, "seed": 42, "cv": 5, "test_size": .2,
        "paths": {"raw": "spam.csv", "train": "train.csv", "test": "test.csv"},
    }


def ring_chart(ham, spam):
    total = ham+spam
    angle = pct(ham, total)
    return f'''<div class="donut" style="background:conic-gradient({COLOR_HAM} 0 {angle:.4f}%, {COLOR_SPAM} {angle:.4f}% 100%)"><div class="donut-center"><strong>{human_pct(spam,total)}</strong><span>SPAM</span></div></div>'''


def bars_distribution(data):
    t = data["train"]; s = data["test"]
    rows = []
    for label, v in [("Train",t), ("Test",s)]:
        total = v["ham"]+v["spam"]
        rows.append(f'''<div class="dataset-row"><div class="dataset-top"><strong>{label}</strong><span>{nformat(total)} email</span></div><div class="stack" role="img" aria-label="{label}: {v['ham']} ham, {v['spam']} spam"><span style="width:{pct(v['ham'],total):.3f}%;background:{COLOR_HAM}"></span><span style="width:{pct(v['spam'],total):.3f}%;background:{COLOR_SPAM}"></span></div><div class="dataset-bottom"><span>Ham: {nformat(v['ham'])} ({human_pct(v['ham'],total)})</span><span>Spam: {nformat(v['spam'])} ({human_pct(v['spam'],total)})</span></div></div>''')
    return ''.join(rows)


def make_hist_svg(hist):
    if hist is None:
        return '<div class="empty-chart"><span class="empty-symbol">▥</span><strong>Biểu đồ histogram sẽ được sinh từ CSV thật</strong><p>Bản xem trước không có dữ liệu phân bố độ dài từng email, nên không dựng số liệu giả.</p></div>'
    a = hist["series"]["ham"]; b = hist["series"]["spam"]
    maximum = max([*a, *b, 1]); L = 34; T = 10; bottom = 160; plot_height = 140
    W = 760; gap=14; nbins=len(a); colwidth=(W-2*L)/nbins
    shapes=[]
    for i,(x,y) in enumerate(zip(a,b)):
        x1=L+i*colwidth
        h1=(x/maximum)*plot_height; h2=(y/maximum)*plot_height
        shapes += [f'<rect x="{x1+1:.2f}" y="{bottom-h1:.2f}" width="{colwidth*.43:.2f}" height="{h1:.2f}" rx="3" fill="{COLOR_HAM}"><title>Khoảng {hist["edges"][i]}-{hist["edges"][i+1]} từ: Ham {x}</title></rect>', f'<rect x="{x1+colwidth*.48:.2f}" y="{bottom-h2:.2f}" width="{colwidth*.43:.2f}" height="{h2:.2f}" rx="3" fill="{COLOR_SPAM}"><title>Khoảng {hist["edges"][i]}-{hist["edges"][i+1]} từ: Spam {y}</title></rect>']
    for j in range(5):
        yy=bottom-j*plot_height/4
        shapes.append(f'<line x1="{L}" y1="{yy:.2f}" x2="{W-L}" y2="{yy:.2f}" stroke="#cdd9e2" stroke-opacity=".26" stroke-dasharray="4 6"/>')
        shapes.append(f'<text x="{L-6}" y="{yy+3:.2f}" text-anchor="end" font-size="10" fill="#8ca0b0">{round(maximum*j/4)}</text>')
    for i in range(0, nbins+1, 2):
        xx=L+i*colwidth
        shapes.append(f'<text x="{xx:.2f}" y="180" text-anchor="middle" font-size="10" fill="#8ca0b0">{hist["edges"][i]}</text>')
    svg_content = "".join(shapes)
    return f'<svg class="hist-svg" viewBox="0 0 {W} 205" role="img" aria-label="Histogram số từ mỗi email trên tập Train theo nhãn">{svg_content}<text x="380" y="203" text-anchor="middle" font-size="11" fill="#8ca0b0">Số từ/email · các giá trị vượt bách phân vị 95 được gộp vào cột cuối</text></svg>'


def rank_terms(rows, color, empty_text):
    if not rows:
        return f'<div class="term-empty">{escape(empty_text)}</div>'
    max_count = rows[0][1]
    return ''.join(f'''<div class="term-row"><span class="term-word">{escape(word)}</span><div class="term-track"><span style="width:{(100*count/max_count):.2f}%;background:{color}"></span></div><span class="term-count">{nformat(count)}</span></div>''' for word,count in rows)


def status_row(title, val, kind, help_txt):
    cls = "good" if kind=="good" else ("warn" if kind=="warn" else "neutral")
    return f'<tr><td><strong>{escape(title)}</strong><small>{escape(help_txt)}</small></td><td><span class="audit-value {cls}">{escape(str(val))}</span></td></tr>'


def audit_rows(data):
    rows=[]
    if data['mode']=='snapshot':
        rows.append(status_row('Train ∩ Test theo clean_text', '0 theo log đã cung cấp', 'good', 'Chưa được tái kiểm từ file CSV hiện tại'))
        rows.append(status_row('Dữ liệu thiếu / nhãn sai', 'Chưa tái kiểm', 'neutral', 'Chạy script từ CSV thật để có audit tự động'))
        rows.append(status_row('Trùng trong từng tập', 'Chưa tái kiểm', 'neutral', 'Chạy script từ CSV thật'))
        return ''.join(rows)
    overlap = data['overlap']; conflicts=data['conflicts']; train_dup=data['internal_train_dup']; test_dup=data['internal_test_dup']
    for t, v, h in [('Trùng Train/Test theo clean_text',overlap,'Cùng văn bản sau chuẩn hóa xuất hiện ở cả hai tập'),('Trùng bên trong Train',train_dup,'Số bản ghi trùng khóa sau chuẩn hóa trong Train'),('Trùng bên trong Test',test_dup,'Số bản ghi trùng khóa sau chuẩn hóa trong Test'),('Văn bản trùng nhưng khác nhãn',conflicts,'Khóa văn bản giống nhau nhưng có cả ham và spam')]:
        rows.append(status_row(t, nformat(v), 'good' if v==0 else 'warn', h))
    for group, key in [('Train','invalid_train'),('Test','invalid_test')]:
        issue=data[key]; val=sum(issue.values())
        rows.append(status_row('Thiếu/rỗng/nhãn sai · '+group, nformat(val), 'good' if val==0 else 'warn', 'Tổng các phép đếm kiểm tra (có thể trùng nhau)'))
    return ''.join(rows)


def metric(name,val,foot,tone='teal'):
    return f'''<div class="metric"><div class="metric-top"><span>{escape(name)}</span><i class="dot {tone}"></i></div><strong>{escape(str(val))}</strong><small>{escape(foot)}</small></div>'''


def render(data):
    date = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y · %H:%M (GMT+7)")
    tr=data['train'];te=data['test']; total=sum(tr.values())+sum(te.values())
    ham=tr['ham']+te['ham'];spam=tr['spam']+te['spam']
    raw=data['raw']; snap=data['mode']=='snapshot'
    banner = '<div class="notice"><strong>CHẾ ĐỘ XEM TRƯỚC · SỐ LIỆU LỊCH SỬ</strong><span>Các con số tổng hợp dưới đây lấy từ ảnh/log đã chia sẻ; không đọc CSV thực tế trong lượt tạo này. Sau khi chạy script tại VS Code, toàn bộ chỉ số sẽ được tính lại từ file Train/Test trên máy.</span></div>' if snap else '<div class="notice success"><strong>BÁO CÁO TỪ CSV THỰC TẾ</strong><span>Được tổng hợp trực tiếp từ dữ liệu cục bộ. Không xuất hoặc tải lên nội dung nguyên văn email.</span></div>'
    class_gap=abs(pct(tr['spam'],sum(tr.values()))-pct(te['spam'],sum(te.values())))
    split_total=total
    sections='''<a href="#overview" class="active">Tổng quan</a><a href="#quality">Chất lượng dữ liệu</a><a href="#distribution">Phân bố nhãn</a><a href="#length">Độ dài email</a><a href="#terms">Từ phổ biến</a><a href="#integrity">Train/Test & leakage</a><a href="#pipeline">Quy trình xử lý</a><a href="#references">Nguồn & tái lập</a>'''
    cards=''.join([metric('EMAIL HỢP LỆ',nformat(total),'Train + Test','teal'),metric('TRAIN',nformat(sum(tr.values())),'Dữ liệu học mô hình','blue'),metric('TEST',nformat(sum(te.values())),'Dữ liệu giữ riêng để đánh giá','orange'),metric('TỶ LỆ SPAM',human_pct(spam,total),'Trên tập đã chia','pink')])
    if raw:
        raw_delta=raw['rows']-total
        raw_html=f'''<div class="raw-comparison"><div><span>Raw · {escape(data['paths']['raw'])}</span><strong>{nformat(raw['rows'])}</strong></div><div class="arrow">→</div><div><span>Sau chuẩn bị</span><strong>{nformat(total)}</strong></div><div><span>Chênh lệch</span><strong>{nformat(raw_delta)}</strong></div></div><p class="muted small">Chênh lệch tổng số dòng không tự động đồng nghĩa toàn bộ là dòng trùng. Các nguyên nhân có thể bao gồm bản ghi rỗng, nhãn không hợp lệ, nội dung sau chuẩn hóa rỗng hoặc trùng lặp.</p>'''
    else:
        raw_html='''<div class="soft-note">Không tìm thấy <code>spam.csv</code> (hoặc file không có cột text,label). Vẫn phân tích được Train/Test; các chỉ số dữ liệu Raw được ghi là chưa có.</div>'''
    counts_table = f'''<table><thead><tr><th>Tập dữ liệu</th><th>Tổng số</th><th>Ham (0)</th><th>Spam (1)</th><th>Spam %</th></tr></thead><tbody><tr><td><strong>Train</strong></td><td>{nformat(sum(tr.values()))}</td><td>{nformat(tr['ham'])}</td><td>{nformat(tr['spam'])}</td><td>{human_pct(tr['spam'],sum(tr.values()))}</td></tr><tr><td><strong>Test</strong></td><td>{nformat(sum(te.values()))}</td><td>{nformat(te['ham'])}</td><td>{nformat(te['spam'])}</td><td>{human_pct(te['spam'],sum(te.values()))}</td></tr><tr class="total"><td><strong>Tổng</strong></td><td>{nformat(total)}</td><td>{nformat(ham)}</td><td>{nformat(spam)}</td><td>{human_pct(spam,total)}</td></tr></tbody></table>'''
    lengths=data['lengths'];lh=lengths['ham'];ls=lengths['spam']
    length_rows=''.join(f'''<tr><td><span class="class-pill {'ham' if cls=='ham' else 'spam'}">{cls.upper()}</span></td><td>{nformat(st['n'])}</td><td>{nformat(st['median_words'])}</td><td>{nformat(st['mean_words'])}</td><td>{nformat(st['median_chars'])}</td><td>{nformat(st['mean_chars'])}</td></tr>''' for cls,st in [('ham',lh),('spam',ls)])
    overlap=data['overlap']
    check_text = ('Không tìm thấy nội dung trùng giữa Train/Test theo hàm clean_text.' if overlap==0 else f'Có {nformat(overlap)} văn bản trùng nhau sau chuẩn hóa giữa Train và Test. Cần rà soát trước khi báo cáo mô hình!')
    check_status='ĐẠT' if overlap==0 else 'CẦN RÀ SOÁT'
    check_kind='good' if overlap==0 else 'warn'
    status_text = '<p class="muted small">Giá trị này được lấy từ lần kiểm tra trước, không phải phép kiểm lại ở chế độ xem trước.</p>' if snap else ''
    method='''<div class="flow-step"><b>01</b><div><strong>Thu thập dữ liệu</strong><span>SpamAssassin Public Corpus → tập hợp nội dung text và nhãn ham/spam.</span></div></div><div class="flow-step"><b>02</b><div><strong>Làm sạch & đối soát</strong><span>Chuẩn hóa nhãn, bỏ rỗng, clean_text, kiểm tra bản ghi trùng và xung đột nhãn.</span></div></div><div class="flow-step"><b>03</b><div><strong>Train/Test có stratify</strong><span>80/20, seed 42; lưu CSV trong data_annotation và tái sử dụng.</span></div></div><div class="flow-step"><b>04</b><div><strong>EDA từ Train</strong><span>Phân bố nhãn, độ dài, nhóm từ phổ biến; không dùng tập Test để lựa chọn đặc trưng.</span></div></div><div class="flow-step"><b>05</b><div><strong>TF-IDF + mô hình</strong><span>Fit vectorizer trong Pipeline khi Training; GridSearchCV 5-fold trên Train.</span></div></div><div class="flow-step"><b>06</b><div><strong>Đánh giá & lưu</strong><span>Chọn theo CV F1 trên Train, đánh giá một lần trên Test, lưu .joblib và báo cáo.</span></div></div>'''

    html_doc='''<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<meta name="description" content="Báo cáo dữ liệu và EDA của Lab1 – Email Spam Classification"/>
<title>LAB1 · Data Intelligence Report</title>
<style>
:root{--bg:#07131e;--panel:#0c1f2b;--panel2:#112b3a;--ink:#e7f4fb;--muted:#9bb5c4;--line:rgba(172,211,229,.14);--teal:#29c6b9;--orange:#f4ac65;--blue:#83a7fa;--pink:#ef84b6;--shadow:0 20px 58px #030c1240}
*{box-sizing:border-box} html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 'Segoe UI',Inter,Arial,sans-serif}body.light{--bg:#eff5f9;--panel:#ffffff;--panel2:#f3f7fa;--ink:#183443;--muted:#607889;--line:rgba(32,77,100,.15);--shadow:0 10px 36px #173d5314}
a{color:inherit;text-decoration:none}a:hover{color:var(--teal)}.layout{display:grid;grid-template-columns:248px 1fr;min-height:100vh}.side{height:100vh;position:sticky;top:0;border-right:1px solid var(--line);padding:30px 21px;display:flex;flex-direction:column;background:var(--panel)}.brand{display:flex;align-items:center;gap:12px;padding:4px 9px 29px;border-bottom:1px solid var(--line)}.brandmark{display:grid;place-items:center;width:42px;height:42px;border-radius:13px;color:#062b35;background:linear-gradient(145deg,#2bd0bd,#83a7fa);font-weight:900;font-size:21px}.brand strong{display:block;font-size:13px;letter-spacing:1px}.brand small{display:block;color:var(--muted);font-size:11px}.side h4{color:var(--muted);font-size:10px;letter-spacing:2px;margin:30px 10px 12px}.nav{display:grid;gap:6px}.nav a{display:block;padding:10px 12px;border-radius:9px;color:var(--muted);font-size:13px}.nav a.active,.nav a:hover{background:var(--panel2);color:var(--ink);box-shadow:inset 3px 0 var(--teal)}.sidefoot{margin-top:auto;padding:14px;border:1px solid var(--line);border-radius:13px;color:var(--muted);font-size:11px}.live-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--teal);margin-right:8px}.main{min-width:0;max-width:1400px;width:100%;padding:30px 43px 70px;margin:auto}.topbar{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap;margin-bottom:20px}.crumb{font-size:11px;color:var(--muted);letter-spacing:2px;text-transform:uppercase}.actions{display:flex;gap:9px}.btn{cursor:pointer;border:1px solid var(--line);border-radius:10px;padding:9px 13px;color:var(--ink);background:var(--panel);font:inherit;font-size:12px}.btn:hover{border-color:var(--teal)}.hero{border:1px solid #39717a55;background:radial-gradient(ellipse at 88% 0%,#1c7e88aa,transparent 46%),linear-gradient(127deg,#0d2735,#102c40 69%,#133650);border-radius:24px;padding:35px 40px 33px;position:relative;overflow:hidden;box-shadow:var(--shadow)}.hero:after{content:'01';position:absolute;right:42px;bottom:-68px;font-size:240px;line-height:1;color:#ffffff08;font-weight:900;pointer-events:none}.eyebrow{color:#8df0e0;font-size:11px;text-transform:uppercase;letter-spacing:2px;font-weight:700}.hero h1{font-size:clamp(29px,4vw,49px);line-height:1.13;letter-spacing:-1.9px;margin:13px 0 16px;color:#f4fcff;max-width:740px}.hero p{max-width:660px;margin:0;color:#c0d7e0}.hero-meta{margin-top:27px;display:flex;gap:10px;flex-wrap:wrap;color:#b5d4dc;font-size:11px}.hero-meta span{border:1px solid #8dd7d53d;padding:5px 12px;border-radius:100px;background:#ffffff0a}.notice{display:grid;grid-template-columns:195px 1fr;gap:18px;margin-top:20px;border:1px solid #f4ac6566;background:#f4ac650b;padding:15px 18px;border-radius:12px;font-size:12px;color:var(--muted)}.notice strong{color:var(--orange);letter-spacing:.5px}.notice.success{border-color:#29c6b966;background:#29c6b90b}.notice.success strong{color:var(--teal)}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px;margin:22px 0 27px}.metric{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:21px 19px}.metric-top{display:flex;justify-content:space-between;color:var(--muted);font-size:10px;letter-spacing:1.4px;font-weight:700}.dot{width:8px;height:8px;border-radius:50%;background:var(--teal)}.dot.blue{background:var(--blue)}.dot.orange{background:var(--orange)}.dot.pink{background:var(--pink)}.metric strong{font-size:34px;display:block;letter-spacing:-1.4px;margin:8px 0 0}.metric small{display:block;color:var(--muted);font-size:11px}.section{scroll-margin-top:20px;margin-top:33px}.section-heading{display:flex;gap:12px;align-items:flex-end;justify-content:space-between;margin-bottom:16px}.section-heading h2{margin:0;font-size:24px;letter-spacing:-.55px}.section-heading p{margin:0;color:var(--muted);font-size:12px}.tag{font-size:10px;text-transform:uppercase;letter-spacing:1.3px;padding:4px 10px;border-radius:100px;color:var(--teal);background:#29c6b916;border:1px solid #29c6b933}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:17px}.grid3{display:grid;grid-template-columns:1.2fr 1fr;gap:17px}.card{background:var(--panel);border:1px solid var(--line);border-radius:17px;padding:24px 24px;overflow:hidden}.card h3{font-size:16px;letter-spacing:-.1px;margin:0 0 6px}.sub{color:var(--muted);font-size:12px;margin:0 0 20px}.muted{color:var(--muted)}.small{font-size:12px}.raw-comparison{display:grid;grid-template-columns:1fr 30px 1fr 1fr;gap:10px;align-items:center;padding:12px 0}.raw-comparison>div:not(.arrow){background:var(--panel2);border-radius:11px;padding:13px}.raw-comparison span{font-size:11px;color:var(--muted);display:block}.raw-comparison strong{font-size:24px;display:block}.arrow{text-align:center;color:var(--teal);font-size:23px}table{border-collapse:collapse;width:100%;font-size:12px}th{text-align:right;color:var(--muted);font-weight:600;font-size:11px;padding:12px 10px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}td{padding:13px 10px;text-align:right;border-bottom:1px solid var(--line)}tr.total td{font-weight:700;background:var(--panel2)}.donut{height:210px;width:210px;flex-shrink:0;border-radius:50%;display:grid;place-items:center}.donut-center{height:155px;width:155px;border-radius:50%;background:var(--panel);display:flex;flex-direction:column;align-items:center;justify-content:center}.donut-center strong{font-size:28px}.donut-center span{font-size:10px;letter-spacing:2px;color:var(--muted)}.donut-layout{display:flex;align-items:center;gap:32px;justify-content:center;margin:20px auto}.legend-row{display:flex;align-items:center;gap:9px;font-size:12px;padding:7px 0}.swatch{width:10px;height:10px;border-radius:3px;background:var(--teal)}.swatch.spam{background:var(--orange)}.dataset-row{margin:21px 0}.dataset-top,.dataset-bottom{display:flex;justify-content:space-between;gap:8px}.dataset-top{font-size:13px}.dataset-top span,.dataset-bottom{color:var(--muted)}.dataset-bottom{margin-top:7px;font-size:10px;flex-wrap:wrap}.stack{width:100%;height:19px;border-radius:12px;overflow:hidden;display:flex;margin-top:9px;background:var(--panel2)}.stack span{display:block;height:100%}.class-pill{display:inline-block;border-radius:5px;padding:3px 9px;font-weight:750;font-size:10px}.class-pill.ham{color:#1ad7c2;background:#29c6b91a}.class-pill.spam{color:#f4ac65;background:#f4ac651a}.hist-svg{width:100%;height:auto;margin-top:5px}.empty-chart{border:1px dashed var(--line);border-radius:12px;display:flex;min-height:230px;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:25px}.empty-chart p{color:var(--muted);font-size:12px;max-width:410px}.empty-symbol{color:var(--teal);font-size:40px}.term-row{display:grid;grid-template-columns:110px 1fr 60px;gap:10px;align-items:center;margin:13px 0;font-size:12px}.term-word{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.term-track{background:var(--panel2);height:9px;border-radius:10px;overflow:hidden}.term-track span{height:100%;display:block;border-radius:10px}.term-count{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}.term-empty{min-height:210px;display:grid;place-items:center;color:var(--muted);font-size:12px;text-align:center;padding:25px}.audit-table td{text-align:left}.audit-table td:last-child{text-align:right}.audit-table small{display:block;color:var(--muted);font-size:11px;margin-top:2px}.audit-value{display:inline-block;padding:4px 11px;border-radius:20px;font-weight:700;font-size:11px}.audit-value.good{color:var(--teal);background:#29c6b91a}.audit-value.warn{color:var(--orange);background:#f4ac651a}.audit-value.neutral{color:var(--muted);background:var(--panel2)}.callout{display:flex;gap:13px;background:#29c6b90d;border:1px solid #29c6b933;border-radius:13px;padding:16px 20px;margin-top:16px}.callout strong{color:var(--teal)}.callout.warn{border-color:#f4ac6533;background:#f4ac650b}.callout.warn strong{color:var(--orange)}.callout p{margin:4px 0;color:var(--muted);font-size:12px}.flow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:11px}.flow-step{display:flex;gap:12px;align-items:flex-start;background:var(--panel);border:1px solid var(--line);padding:16px;border-radius:13px}.flow-step b{border:1px solid #29c6b94d;padding:5px 7px;border-radius:7px;color:var(--teal);font-size:12px}.flow-step strong{display:block;font-size:12px}.flow-step span{display:block;font-size:11px;color:var(--muted);margin-top:4px}.codebox{background:var(--panel2);border-radius:10px;padding:14px 18px;font-family:Consolas,'Courier New',monospace;font-size:12px;line-height:1.9;overflow-x:auto;white-space:pre-wrap;overflow-wrap:anywhere;color:var(--ink)}.foot{margin-top:35px;color:var(--muted);font-size:11px;text-align:center;padding:25px;border-top:1px solid var(--line)}.soft-note{color:var(--muted);background:var(--panel2);padding:16px;border-radius:9px}.source-list{margin:0;padding-left:18px;color:var(--muted);font-size:12px}.source-list li{padding:5px 0}.kbd{display:inline-block;background:var(--panel2);border:1px solid var(--line);border-radius:5px;padding:0 6px;color:var(--ink)}
@media(max-width:1100px){.layout{grid-template-columns:1fr}.side{display:none}.main{padding:22px}.metrics{grid-template-columns:repeat(2,1fr)}}@media(max-width:700px){.hero{padding:29px 22px}.metrics,.grid2,.grid3,.flow{grid-template-columns:1fr}.main{padding:15px}.card{padding:17px}.notice{grid-template-columns:1fr}.donut-layout{gap:13px;flex-wrap:wrap}.section-heading{display:block}.raw-comparison{grid-template-columns:1fr 20px 1fr}.raw-comparison>div:last-child{grid-column:1/-1}.section-heading h2{font-size:20px}}@media print{body{--bg:#fff;--panel:#fff;--panel2:#f4f8fa;--ink:#1b3541;--muted:#627785;--line:#dce6ec;color:#1b3541;font-size:10px}.layout{display:block}.side,.actions{display:none}.main{padding:10px;max-width:none}.hero{background:#123749!important;print-color-adjust:exact;-webkit-print-color-adjust:exact}.metrics{grid-template-columns:repeat(4,1fr)}.grid2,.grid3{break-inside:avoid}.card,.section,.metric{break-inside:avoid}.hero{break-inside:avoid}}
</style>
</head>
<body>
<div class="layout"><aside class="side"><div class="brand"><div class="brandmark">G2</div><div><strong>GROUP2_ML</strong><small>LAB1 · DATA REPORT</small></div></div><h4>ĐIỀU HƯỚNG</h4><nav class="nav">{{NAV}}</nav><div class="sidefoot"><span class="live-dot"></span>OFFLINE REPORT<br/>Không tải dữ liệu email lên Internet.</div></aside><main class="main"><div class="topbar"><div class="crumb">GROUP 2 / MACHINE LEARNING / PROJECT 01 / DATA AUDIT</div><div class="actions"><button class="btn" onclick="document.body.classList.toggle('light')">◐ Đổi giao diện</button><button class="btn" onclick="window.print()">⎙ In / Lưu PDF</button></div></div><section class="hero" id="overview"><span class="eyebrow">Supervised learning / Classification / Dataset analytics</span><h1>Email Spam Classification<br/>Data Intelligence Report</h1><p>Báo cáo khám phá dữ liệu, kiểm tra chất lượng và sự độc lập Train/Test. Nguồn dữ liệu: <strong>SpamAssassin Public Corpus</strong>; hai lớp <strong>Ham (0)</strong> và <strong>Spam (1)</strong>.</p><div class="hero-meta"><span>GROUP2_ML · Lab1</span><span>SEED = {{SEED}}</span><span>Stratified split = {{SPLIT}}</span><span>5-fold CV để chọn mô hình</span><span>{{DATE}}</span></div></section>{{BANNER}}
<div class="metrics">{{METRICS}}</div>
<section class="section" id="quality"><div class="section-heading"><h2>01. Chất lượng dữ liệu</h2><span class="tag">DATA AUDIT</span></div><div class="grid2"><div class="card"><h3>Đối chiếu Raw → tập đã chia</h3><p class="sub">Theo dõi lượng dữ liệu từ file gốc đến Train/Test</p>{{RAWHTML}}</div><div class="card"><h3>Kiểm tra tính hợp lệ</h3><p class="sub">Các phép kiểm tra được tính trên file CSV khi tạo báo cáo</p><table class="audit-table"><tbody>{{AUDIT_ROWS}}</tbody></table></div></div></section>
<section class="section" id="distribution"><div class="section-heading"><h2>02. Phân bố Ham và Spam</h2><span class="tag">CLASS BALANCE</span></div><div class="grid3"><div class="card"><h3>Cơ cấu nhãn của dữ liệu hợp lệ</h3><p class="sub">Tổng hợp từ Train + Test</p><div class="donut-layout">{{DONUT}}<div><div class="legend-row"><i class="swatch"></i> Ham (0) — <strong>{{HAM}}</strong></div><div class="legend-row"><i class="swatch spam"></i> Spam (1) — <strong>{{SPAM}}</strong></div><p class="muted small">Ham chiếm ưu thế. Do đó nhóm dùng <strong>F1 của lớp Spam</strong> trong Cross-Validation thay vì chỉ Accuracy.</p></div></div></div><div class="card"><h3>Phân bố theo Train và Test</h3><p class="sub">Chia phân tầng (stratify), giữ tỷ lệ hai lớp gần nhau</p>{{BAR_DIST}}<p class="muted small">Chênh lệch tỷ lệ Spam giữa hai tập: <b>{{CLASS_GAP}}</b> điểm phần trăm.</p></div></div><div class="card" style="margin-top:17px"><h3>Bảng thống kê nhãn</h3><p class="sub">Dùng để trình bày trước giảng viên và kiểm tra tính nhất quán</p>{{COUNTS_TABLE}}</div></section>
<section class="section" id="length"><div class="section-heading"><h2>03. Độ dài email trong Train</h2><span class="tag">TEXT LENGTH</span></div><div class="card"><h3>Thống kê độ dài theo nhãn</h3><p class="sub">Không sử dụng nội dung Test để lựa chọn đặc trưng</p><table><thead><tr><th>Nhãn</th><th>Số email</th><th>Trung vị từ</th><th>TB số từ</th><th>Trung vị ký tự</th><th>TB ký tự</th></tr></thead><tbody>{{LENGTH_ROWS}}</tbody></table></div><div class="card" style="margin-top:17px"><h3>Histogram · số từ trong mỗi email</h3><p class="sub">So sánh phân bố độ dài giữa Ham và Spam trên tập Train</p><div class="legend-row"><i class="swatch"></i> Ham <i class="swatch spam" style="margin-left:17px"></i> Spam</div>{{HIST}}</div></section>
<section class="section" id="terms"><div class="section-heading"><h2>04. Từ xuất hiện thường xuyên</h2><span class="tag">TRAIN ONLY</span></div><div class="grid2"><div class="card"><h3>Top từ ở email Ham</h3><p class="sub">Đếm tổng số lần xuất hiện; chỉ hiển thị từ phổ biến</p>{{TERMS_HAM}}</div><div class="card"><h3>Top từ ở email Spam</h3><p class="sub">Min_df >= 2–5 tùy kích thước lớp; bỏ từ dừng tiếng Anh</p>{{TERMS_SPAM}}</div></div><div class="callout"><span>ⓘ</span><div><strong>Lưu ý về từ phổ biến</strong><p>Đây là thống kê EDA bằng CountVectorizer, <strong>không phải trọng số TF-IDF của mô hình</strong>. TF-IDF được fit riêng trong mỗi fold Training để hạn chế rò rỉ dữ liệu.</p></div></div></section>
<section class="section" id="integrity"><div class="section-heading"><h2>05. Độ độc lập Train/Test</h2><span class="tag">LEAKAGE CHECK</span></div><div class="grid2"><div class="card"><h3>Kiểm tra chồng lặp nội dung</h3><p class="sub">Chuẩn hóa bằng chính hàm clean_text trong pipeline</p><div style="font-size:38px;font-weight:800;line-height:1.15;margin:12px 0;color:var(--teal)">{{OVERLAP}}</div><span class="audit-value {{CHECK_KIND}}">{{CHECK_STATUS}}</span><p class="muted small">{{CHECK_TEXT}}</p>{{STATUS_TEXT}}</div><div class="card"><h3>Cách bảo vệ tập Test</h3><p class="sub">Tránh tình trạng kết quả Test đẹp do đã xem trước thông tin</p><div class="flow-step" style="margin-bottom:9px"><b>✓</b><div><strong>Chỉ phân tích từ phổ biến trên Train</strong><span>Không fit bộ trích chọn từ vựng trên Test.</span></div></div><div class="flow-step"><b>✓</b><div><strong>Fit TF-IDF bên trong Pipeline</strong><span>GridSearchCV fit lại vectorizer trong mỗi fold của Train.</span></div></div><div class="flow-step"><b>✓</b><div><strong>Chọn theo CV F1</strong><span>Tập Test chỉ dùng sau khi chốt lựa chọn mô hình.</span></div></div></div></div></section>
<section class="section" id="pipeline"><div class="section-heading"><h2>06. Quy trình dữ liệu đến mô hình</h2><span class="tag">METHODOLOGY</span></div><div class="flow">{{METHOD}}</div><div class="callout warn"><span>!</span><div><strong>Không đồng nhất “Data Annotation” với dự đoán</strong><p>Trong cấu trúc này, <code>data/data_annotation/</code> lưu Train/Test có nhãn được chuẩn bị sẵn. Đây không phải model đã huấn luyện. Model sau Training nằm ở <code>model/saved_models/</code>.</p></div></div></section>
<section class="section" id="references"><div class="section-heading"><h2>07. Nguồn dữ liệu & khả năng tái lập</h2><span class="tag">REPRODUCIBILITY</span></div><div class="grid2"><div class="card"><h3>Đầu vào, đầu ra</h3><p class="sub">Các đường dẫn tương đối theo thư mục Lab1</p><div class="codebox">data/raw_data/{{RAW_NAME}}<br/>data/data_annotation/{{TRAIN_NAME}}<br/>data/data_annotation/{{TEST_NAME}}<br/>report/data.html</div><p class="muted small">Đường dẫn mặc định lấy từ <code>Lab1.paths</code>. Có thể chỉ định file bằng đối số CLI.</p></div><div class="card"><h3>Minh bạch phương pháp</h3><ul class="source-list"><li>Nguồn: <strong>Apache SpamAssassin Public Corpus</strong>, gồm easy_ham và spam.</li><li>Thực nghiệm: <strong>SEED {{SEED}}</strong>, <strong>Train/Test {{SPLIT}}</strong>, <strong>CV {{CV}}</strong>.</li><li>Mỗi lần xuất HTML thực tế sẽ đọc lại CSV, tính lại các chỉ số.</li><li>HTML không chứa nội dung nguyên văn email hoặc model nhị phân.</li><li>Báo cáo Model: <code>report/eval_result/model_results.md</code>; manifest: <code>run_manifest.json</code>.</li></ul></div></div><div class="card" style="margin-top:17px"><h3>Lệnh tạo lại báo cáo từ dữ liệu trên máy</h3><div class="codebox">python -m Lab1.scripts.generate_data_report<br/># Hoặc chỉ định vị trí đầu ra:<br/>python -m Lab1.scripts.generate_data_report --output Lab1/report/data.html</div><p class="muted small">Chạy trong Terminal tại thư mục gốc GROUP2_ML, chọn môi trường Python .venv đã cài theo requirements.txt.</p></div></section><footer class="foot">GROUP2_ML · LAB1 / DATA INTELLIGENCE REPORT · {{DATE}}<br/>Báo cáo mang tính phân tích dữ liệu, không thay thế đánh giá mô hình trên tập Test.</footer></main></div><script>document.querySelectorAll('.nav a').forEach(a=>a.addEventListener('click',()=>{document.querySelectorAll('.nav a').forEach(x=>x.classList.remove('active'));a.classList.add('active')}));</script></body></html>'''
    replacements = {
        'NAV':sections,'SEED':str(data['seed']),'SPLIT':f"{round((1-float(data['test_size']))*100)}/{round(float(data['test_size'])*100)}",'CV':str(data['cv']),
        'DATE':date,'BANNER':banner,'METRICS':cards,'RAWHTML':raw_html,'AUDIT_ROWS':audit_rows(data),'DONUT':ring_chart(ham,spam),
        'HAM':nformat(ham),'SPAM':nformat(spam),'BAR_DIST':bars_distribution(data),'CLASS_GAP':f"{class_gap:.2f}".replace('.',','),
        'COUNTS_TABLE':counts_table,'LENGTH_ROWS':length_rows,'HIST':make_hist_svg(data['hist']),
        'TERMS_HAM':rank_terms(data['terms']['ham'], COLOR_HAM, 'Sẽ hiển thị sau khi chạy với train.csv thật.'),
        'TERMS_SPAM':rank_terms(data['terms']['spam'], COLOR_SPAM, 'Sẽ hiển thị sau khi chạy với train.csv thật.'),
        'OVERLAP':nformat(overlap),'CHECK_KIND':check_kind,'CHECK_STATUS':check_status,'CHECK_TEXT':check_text,
        'STATUS_TEXT':status_text,'METHOD':method,'RAW_NAME':escape(data['paths']['raw']),
        'TRAIN_NAME':escape(data['paths']['train']),'TEST_NAME':escape(data['paths']['test']),
    }
    for key,value in replacements.items():
        html_doc=html_doc.replace('{{'+key+'}}', str(value))
    return html_doc


def main():
    parser=argparse.ArgumentParser(description='Tạo báo cáo EDA dạng HTML, không xuất nguyên văn email')
    parser.add_argument('--raw', type=Path, help='CSV đầu vào gốc (mặc định Lab1.paths.SPAM_CSV)')
    parser.add_argument('--train', type=Path, help='Train CSV (mặc định Lab1.paths.TRAIN_CSV)')
    parser.add_argument('--test', type=Path, help='Test CSV (mặc định Lab1.paths.TEST_CSV)')
    parser.add_argument('--output', type=Path, help='Đường dẫn file HTML xuất ra (mặc định Lab1/report/data.html)')
    parser.add_argument('--snapshot', action='store_true', help='Chế độ mẫu từ số liệu cũ, không tính lại từ CSV')
    args=parser.parse_args()
    output=args.output if args.output else Path(__file__).resolve().parents[1]/'report'/'data.html'
    try:
        data=load_snapshot() if args.snapshot else load_live(args.raw,args.train,args.test)
        html_doc=render(data)
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(html_doc,encoding='utf-8')
        print('Đã tạo:', output.resolve())
        print('Chế độ:', 'Xem trước (số liệu lịch sử)' if args.snapshot else 'Phân tích từ CSV thật')
        print('Tổng:',sum(data['train'].values())+sum(data['test'].values()),'| Train:',sum(data['train'].values()),'| Test:',sum(data['test'].values()))
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.exit(status=2,message=f'Không thể tạo báo cáo: {exc}\n')

if __name__=='__main__':
    main()
