"""Lab 2 retrospective evaluation and HTML report.

Test labels are used ONLY for scoring, never to create forecast features.
Run from repository root: python -X utf8 -m Lab2.scripts.evaluate
"""
from __future__ import annotations

import json
from html import escape

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from Lab2.config import TEST_START, HORIZON, KEYS, STORES, FAMILIES
from Lab2.paths import MODEL, REPORT, RESULTS, PREDICTIONS
from Lab2.data.scripts.feature_engineering import (
    load_data,
    build_features,
    baseline_7d,
    regression_metrics,
)

HTML_PATH = REPORT.parent.parent / "evaluation.html"


def calculate_mape(actual, predicted):
    """MAPE (%) on rows with actual > 0; return (value, n_valid, n_excluded).

    Standard MAPE is undefined at actual == 0. We explicitly exclude them.
    """
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("MAPE: actual and predicted must have equal nonzero length")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("MAPE: actual and predicted must be finite")
    if (actual < 0).any():
        raise ValueError("MAPE: actual sales must not be negative")

    valid = actual > 0
    valid_count = int(valid.sum())
    excluded_count = len(actual) - valid_count
    if valid_count == 0:
        return None, 0, excluded_count
    error_pct = np.abs((actual[valid] - predicted[valid]) / actual[valid]) * 100
    return float(np.mean(error_pct)), valid_count, excluded_count


def create_charts(data, model_scores, base_scores):
    charts = []
    daily = (
        data.groupby("date", as_index=False)[
            ["actual_sales", "predicted_sales", "baseline_7d"]
        ]
        .sum()
        .sort_values("date")
    )

    fig = go.Figure()
    for column, label, color in [
        ("actual_sales", "Thực tế", "#2563a6"),
        ("predicted_sales", "Random Forest", "#087f8c"),
        ("baseline_7d", "Baseline 7 ngày", "#d28a30"),
    ]:
        fig.add_trace(go.Scatter(
            x=daily["date"], y=daily[column], mode="lines+markers",
            name=label, line=dict(color=color, width=2.5),
            hovertemplate="%{x|%d/%m/%Y}<br>Tổng sales: %{y:,.1f}<extra></extra>",
        ))
    fig.update_layout(
        title="01. Doanh số thực tế và dự đoán theo ngày",
        xaxis_title="Ngày Test", yaxis_title="Tổng sales của 36 chuỗi",
        hovermode="x unified",
    )
    charts.append(fig)

    model_rmse = float(model_scores["rmse"])
    base_rmse = float(base_scores["rmse"])
    fig = go.Figure(go.Bar(
        x=["Random Forest", "Baseline 7 ngày"],
        y=[model_rmse, base_rmse],
        marker_color=["#087f8c", "#d28a30"],
        text=[f"{model_rmse:,.2f}", f"{base_rmse:,.2f}"],
        textposition="outside",
        hovertemplate="%{x}<br>RMSE: %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="02. So sánh RMSE trên tập Test",
        yaxis_title="RMSE (thấp hơn là tốt hơn)",
        yaxis_range=[0, max(model_rmse, base_rmse, 1) * 1.25],
    )
    charts.append(fig)

    residual = data["actual_sales"] - data["predicted_sales"]
    fig = go.Figure(go.Histogram(
        x=residual, nbinsx=45, marker_color="#2563a6",
        hovertemplate="Sai số: %{x:,.1f}<br>Số bản ghi: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#c84b55",
                  annotation_text="Sai số = 0")
    fig.update_layout(
        title="03. Phân phối sai số dự đoán",
        xaxis_title="Sai số = Thực tế - Dự đoán", yaxis_title="Số bản ghi",
        bargap=0.04,
    )
    charts.append(fig)

    # Fourth plot to meet the lecturer's explicit MAPE requirement visually.
    if model_scores["mape"] is not None and base_scores["mape"] is not None:
        fig = go.Figure(go.Bar(
            x=["Random Forest", "Baseline 7 ngày"],
            y=[model_scores["mape"], base_scores["mape"]],
            marker_color=["#087f8c", "#d28a30"],
            text=[f'{model_scores["mape"]:.2f}%', f'{base_scores["mape"]:.2f}%'],
            textposition="outside",
            hovertemplate="%{x}<br>MAPE: %{y:.2f}%<extra></extra>",
        ))
        fig.update_layout(
            title="04. So sánh MAPE trên tập Test",
            yaxis_title="MAPE (%) — thấp hơn là tốt hơn",
            yaxis_range=[0, max(model_scores["mape"], base_scores["mape"], 1) * 1.25],
        )
        charts.append(fig)

    for fig in charts:
        fig.update_layout(
            template="plotly_white", height=410,
            margin=dict(l=45, r=25, t=70, b=55),
            font=dict(family="Arial", size=12),
            title_font=dict(size=17, color="#15344c"),
        )
    return charts


def create_html(data, model_scores, base_scores):
    charts = create_charts(data, model_scores, base_scores)
    blocks = []
    for i, fig in enumerate(charts):
        blocks.append(
            '<section class="chart-card">' + to_html(
                fig, full_html=False,
                include_plotlyjs=(i == 0),
                config={"displaylogo": False, "responsive": True},
            ) + '</section>'
        )

    base_rmse = float(base_scores["rmse"])
    reduction = (
        (base_rmse - float(model_scores["rmse"])) / base_rmse * 100
        if base_rmse > 0 else None
    )
    improvement = (
        f"RMSE thấp hơn Baseline khoảng {reduction:.1f}%."
        if reduction is not None else "Không xác định được phần trăm cải thiện RMSE."
    )
    mape_model = (
        f'{model_scores["mape"]:.2f}%'
        if model_scores["mape"] is not None else "Không xác định"
    )
    mape_base = (
        f'{base_scores["mape"]:.2f}%'
        if base_scores["mape"] is not None else "Không xác định"
    )
    n_excluded = model_scores["mape_excluded_zero_actual"]
    n_valid = model_scores["mape_valid_rows"]
    start = data["date"].min().strftime("%d/%m/%Y")
    end = data["date"].max().strftime("%d/%m/%Y")
    chart_html = "".join(blocks)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lab 2 | Đánh giá mô hình</title>
<style>
* {{box-sizing:border-box}}
body {{margin:0;background:#f3f7fb;font-family:Arial,sans-serif;color:#19354b}}
.container {{max-width:1160px;margin:auto;padding:30px 20px 50px}}
.header {{background:linear-gradient(115deg,#102c45,#087f8c);color:white;padding:35px;border-radius:18px}}
.header h1 {{margin:8px 0 12px;font-size:30px}}
.header p {{margin:0;color:#dceef3;line-height:1.6}}
.tag {{font-size:12px;letter-spacing:2px;font-weight:bold}}
.stats {{display:grid;grid-template-columns:repeat(5,1fr);gap:15px;margin:22px 0}}
.stat,.chart-card,.note {{background:white;padding:20px;border-radius:13px;box-shadow:0 2px 12px #15344c0d}}
.stat small {{color:#61788a}}
.stat strong {{display:block;margin-top:10px;font-size:25px}}
.charts {{display:grid;grid-template-columns:1fr 1fr;gap:17px}}
.chart-card {{padding:10px;overflow:hidden}}
.chart-card:first-child {{grid-column:1/-1}}
.note {{margin-top:20px;line-height:1.7}}
.note h2 {{margin-top:0}}
@media(max-width:950px) {{.stats {{grid-template-columns:repeat(3,1fr)}}}}
@media(max-width:800px) {{.charts {{grid-template-columns:1fr}}.chart-card:first-child {{grid-column:auto}}}}
@media(max-width:480px) {{.stats {{grid-template-columns:1fr 1fr}}}}
</style>
</head>
<body><div class="container">
<header class="header"><div class="tag">GROUP 2 · MACHINE LEARNING · LAB 2</div>
<h1>Đánh giá mô hình dự báo doanh số</h1>
<p>Random Forest · Test {start} – {end}<br>Đánh giá hồi cứu trên tập Test nội bộ.</p></header>
<div class="stats">
<div class="stat"><small>Số bản ghi Test</small><strong>{len(data):,}</strong></div>
<div class="stat"><small>Model MSE</small><strong>{model_scores['mse']:,.2f}</strong></div>
<div class="stat"><small>Model RMSE</small><strong>{model_scores['rmse']:,.2f}</strong></div>
<div class="stat"><small>Model R²</small><strong>{model_scores['r2']:.4f}</strong></div>
<div class="stat"><small>Model MAPE</small><strong>{escape(mape_model)}</strong></div>
</div>
<main class="charts">{chart_html}</main>
<section class="note"><h2>Nhận xét kết quả</h2>
<p><b>Random Forest – MSE:</b> {model_scores['mse']:,.2f}<br>
<b>Random Forest – RMSE:</b> {model_scores['rmse']:,.2f}<br>
<b>Random Forest – R²:</b> {model_scores['r2']:.4f}<br>
<b>Random Forest – MAPE:</b> {escape(mape_model)}<br>
<b>Baseline 7 ngày – MAPE:</b> {escape(mape_base)}<br>
<b>MAE (tham khảo):</b> {model_scores['mae']:,.2f}</p>
<p><b>So với Baseline:</b> {escape(improvement)}</p>
<p><b>Cách tính MAPE:</b> lấy trung bình của |thực tế − dự đoán| / thực tế × 100%,
chỉ trên <b>{n_valid:,} dòng có actual_sales &gt; 0</b>;
<b>{n_excluded:,} dòng actual_sales = 0 được loại khỏi MAPE</b> vì phép chia cho 0 không xác định.
MSE, RMSE, R² và MAE vẫn tính trên toàn bộ {len(data):,} dòng Test.</p>
<p>Biểu đồ 01 cộng doanh số của 36 chuỗi theo từng ngày để xem xu hướng.
Các chỉ số đánh giá được tính trên bản ghi riêng lẻ, không tính trên tổng doanh số ngày.</p>
<p>Biểu đồ sai số: số dương là dự đoán thấp hơn thực tế, số âm là dự đoán cao hơn.</p>
<p><b>Lưu ý:</b> MAPE có thể rất cao khi actual_sales gần 0; đây là đánh giá hồi cứu.
Nhãn Test chỉ dùng để chấm điểm sau dự đoán, không dùng tạo đặc trưng.</p>
</section></div></body></html>"""
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html, encoding="utf-8")
    return HTML_PATH


def main():
    if not MODEL.is_file() or not REPORT.is_file():
        raise FileNotFoundError("Run python -m Lab2.scripts.training first")

    train = load_data("train")
    test = load_data("test")
    end = TEST_START + pd.Timedelta(days=HORIZON - 1)
    target = test.loc[test["date"].between(TEST_START, end)].copy()
    expected_rows = len(STORES) * len(FAMILIES) * HORIZON
    if len(target) != expected_rows:
        raise ValueError("Test does not contain full 14-day selected subset")

    history = train.loc[train["date"] < TEST_START].copy()
    X = build_features(target, history, TEST_START)
    model = joblib.load(MODEL)  # Only load this project's trusted model file.
    prediction = np.maximum(0, model.predict(X))
    base = baseline_7d(target, history, TEST_START)

    actual = target["sales"].to_numpy(dtype=float)
    model_scores = regression_metrics(actual, prediction)
    base_scores = regression_metrics(actual, base)

    # Only addition to evaluation metrics: standard MAPE, with explicit zero handling.
    model_mape, valid_count, excluded_count = calculate_mape(actual, prediction)
    baseline_mape, _, _ = calculate_mape(actual, base)
    for scores, mape in ((model_scores, model_mape), (base_scores, baseline_mape)):
        scores["mape"] = mape
        scores["mape_valid_rows"] = valid_count
        scores["mape_excluded_zero_actual"] = excluded_count

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["status"] = "evaluated"
    report["test"] = {
        "rows": len(target), "start": str(TEST_START.date()),
        "end": str(end.date()), "model": model_scores,
        "baseline_7d": base_scores,
        "note": "Retrospective internal Test evaluation; no Test targets in feature generation",
        "mape_definition": "Mean absolute percentage error (%) on rows with actual_sales > 0; zero actual rows excluded",
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = target[["date", *KEYS, "sales"]].rename(
        columns={"sales": "actual_sales"}
    ).copy()
    out["predicted_sales"] = prediction
    out["baseline_7d"] = base
    out.to_csv(PREDICTIONS, index=False, encoding="utf-8")

    html_path = create_html(out, model_scores, base_scores)
    print("=== LAB 2 TEST EVALUATION (14 days) ===")
    print("Model:", model_scores)
    print("Baseline 7 days:", base_scores)
    print("[OK] Saved:", REPORT)
    print("[OK] Predictions:", PREDICTIONS)
    print("[OK] HTML report:", html_path)


if __name__ == "__main__":
    main()
