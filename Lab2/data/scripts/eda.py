
"""Lab 2 - EDA: phan tich du lieu Train va tao bao cao HTML.

Outputs:
- Lab2/report/figures/01_daily_sales.png
- Lab2/report/figures/02_family_sales.png
- Lab2/report/data.html

Chi su dung Train; khong doc Test va khong train model.
"""

from __future__ import annotations

from html import escape

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from Lab2.paths import FIGURES
from Lab2.data.scripts.feature_engineering import load_data


REPORT_DIR = FIGURES.parent
HTML_PATH = REPORT_DIR / "data.html"

WEEKDAYS = [
    "Thứ hai", "Thứ ba", "Thứ tư",
    "Thứ năm", "Thứ sáu", "Thứ bảy", "Chủ nhật",
]


def prepare_data():
    """Đọc và kiểm tra dữ liệu Train đã được rút gọn."""
    data = load_data("train").copy()

    required = {
        "date", "store_nbr", "family", "sales", "onpromotion"
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Thieu cot: {sorted(missing)}")

    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["sales"] = pd.to_numeric(data["sales"], errors="raise")
    data["onpromotion"] = pd.to_numeric(
        data["onpromotion"], errors="raise"
    )

    if data.empty:
        raise ValueError("Tap Train rong")

    if data[list(required)].isna().any().any():
        raise ValueError("Du lieu Train co gia tri thieu")

    if (data["sales"] < 0).any():
        raise ValueError("Sales khong duoc am")

    data = data.sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)

    data["weekday"] = data["date"].dt.dayofweek
    return data


def save_png_figures(data):
    """Giữ hai biểu đồ PNG đã dùng trong Lab."""
    FIGURES.mkdir(parents=True, exist_ok=True)

    daily = data.groupby("date")["sales"].sum()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily.index, daily.values, color="#087f8c")
    ax.set_title("Total daily sales (Train subset)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_daily_sales.png", dpi=150)
    plt.close(fig)

    family = (
        data.groupby("family")["sales"]
        .sum()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(family.index, family.values, color="#087f8c")
    ax.set_title("Total sales by product family (Train subset)")
    ax.set_xlabel("Total sales")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_family_sales.png", dpi=150)
    plt.close(fig)


def make_charts(data):
    """Tạo sáu biểu đồ Plotly tương tác."""
    charts = []

    # 1. Tổng doanh số theo ngày
    daily = (
        data.groupby("date", as_index=False)["sales"]
        .sum()
        .sort_values("date")
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["sales"],
        mode="lines",
        name="Doanh số",
        line=dict(color="#087f8c", width=2.5),
        hovertemplate="%{x|%d/%m/%Y}<br>Sales: %{y:,.1f}<extra></extra>",
    ))
    fig.update_layout(
        title="01. Xu hướng tổng doanh số theo ngày",
        xaxis_title="Ngày",
        yaxis_title="Tổng sales",
    )
    charts.append(fig)

    # 2. Tổng doanh số theo nhóm sản phẩm
    family = (
        data.groupby("family", as_index=False)["sales"]
        .sum()
        .sort_values("sales")
    )

    fig = go.Figure(go.Bar(
        x=family["sales"],
        y=family["family"],
        orientation="h",
        marker_color="#087f8c",
        hovertemplate="%{y}<br>Sales: %{x:,.1f}<extra></extra>",
    ))
    fig.update_layout(
        title="02. Tổng doanh số theo nhóm sản phẩm",
        xaxis_title="Tổng sales",
        yaxis_title="Nhóm sản phẩm",
    )
    charts.append(fig)

    # 3. Tổng doanh số theo cửa hàng
    stores = (
        data.groupby("store_nbr", as_index=False)["sales"]
        .sum()
        .sort_values("store_nbr")
    )

    fig = go.Figure(go.Bar(
        x=[f"Cửa hàng {int(x):02d}" for x in stores["store_nbr"]],
        y=stores["sales"],
        marker_color="#2563a6",
        hovertemplate="%{x}<br>Sales: %{y:,.1f}<extra></extra>",
    ))
    fig.update_layout(
        title="03. Tổng doanh số theo cửa hàng",
        xaxis_title="Cửa hàng",
        yaxis_title="Tổng sales",
    )
    charts.append(fig)

    # 4. Trung bình doanh số mỗi bản ghi theo thứ
    weekday_avg = (
        data.groupby("weekday")["sales"]
        .mean()
        .reindex(range(7))
        .fillna(0)
    )

    fig = go.Figure(go.Bar(
        x=WEEKDAYS,
        y=weekday_avg.values,
        marker_color="#14a39a",
        hovertemplate="%{x}<br>Trung bình: %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="04. Doanh số trung bình theo thứ trong tuần",
        xaxis_title="Thứ",
        yaxis_title="Sales trung bình / bản ghi",
    )
    charts.append(fig)

    # 5. Phân phối doanh số (bao gồm các dòng sales = 0)
    fig = go.Figure(go.Histogram(
        x=data["sales"],
        nbinsx=50,
        marker_color="#2563a6",
        hovertemplate="Khoảng sales: %{x:,.1f}<br>Số dòng: %{y}<extra></extra>",
    ))
    fig.update_layout(
        title="05. Phân phối doanh số",
        xaxis_title="Sales mỗi bản ghi",
        yaxis_title="Số bản ghi",
        bargap=0.04,
    )
    charts.append(fig)

    # 6. Mức khuyến mãi và doanh số trung bình
    # Phân nhóm cho dễ đọc; không diễn giải là quan hệ nhân quả.
    labels = ["0", "1", "2–5", "6–10", "11–25", ">25"]
    promo_group = pd.cut(
        data["onpromotion"],
        bins=[-0.001, 0, 1, 5, 10, 25, float("inf")],
        labels=labels,
    )

    promo = (
        data.assign(promo_group=promo_group)
        .groupby("promo_group", observed=True)["sales"]
        .agg(mean_sales="mean", rows="size")
        .reindex(labels)
    )
    promo = promo.dropna(subset=["mean_sales"])

    fig = go.Figure(go.Bar(
        x=promo.index.astype(str),
        y=promo["mean_sales"],
        customdata=promo["rows"],
        marker_color="#d38b31",
        hovertemplate=(
            "Khuyến mãi: %{x}<br>"
            "Sales TB: %{y:,.2f}<br>"
            "Số bản ghi: %{customdata:,}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="06. Khuyến mãi và doanh số trung bình",
        xaxis_title="Số mặt hàng khuyến mãi (theo nhóm)",
        yaxis_title="Sales trung bình / bản ghi",
    )
    charts.append(fig)

    for fig in charts:
        fig.update_layout(
            template="plotly_white",
            height=390,
            margin=dict(l=45, r=25, t=65, b=55),
            font=dict(family="Arial", size=12),
            title_font=dict(size=18, color="#15344c"),
            hovermode="closest",
        )

    return charts


def create_html(data, charts):
    """Xuất một HTML độc lập, có thể mở trực tiếp trong trình duyệt."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    total_sales = float(data["sales"].sum())
    zero_rate = float((data["sales"] == 0).mean() * 100)
    date_start = data["date"].min().strftime("%d/%m/%Y")
    date_end = data["date"].max().strftime("%d/%m/%Y")

    top_family = (
        data.groupby("family")["sales"].sum().idxmax()
    )

    # Nhúng thư viện Plotly vào HTML để xem được cả khi offline.
    blocks = []
    for i, fig in enumerate(charts):
        chart_html = to_html(
            fig,
            full_html=False,
            include_plotlyjs=True if i == 0 else False,
            config={
                "displaylogo": False,
                "responsive": True,
            },
        )
        blocks.append(
            f'<section class="chart-card">{chart_html}</section>'
        )

    cards = "".join(blocks)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lab 2 | Phân tích dữ liệu doanh số</title>
<style>
* {{box-sizing:border-box}}
body {{
  margin:0;
  background:#f3f7fb;
  font-family:Arial, sans-serif;
  color:#19354b;
}}
.container {{max-width:1200px;margin:auto;padding:30px 20px 50px}}
.header {{
  background:linear-gradient(115deg,#102c45,#087f8c);
  color:white;padding:35px;border-radius:18px;
}}
.header h1 {{margin:8px 0 12px;font-size:30px}}
.header p {{line-height:1.6;margin:0;color:#dceef3}}
.tag {{font-size:12px;letter-spacing:2px;font-weight:bold}}
.stats {{
  display:grid;grid-template-columns:repeat(4,1fr);
  gap:15px;margin:22px 0;
}}
.stat,.chart-card,.note {{
  background:white;border-radius:13px;
  padding:20px;box-shadow:0 2px 12px #15344c0d;
}}
.stat small {{color:#61788a}}
.stat strong {{display:block;font-size:25px;margin-top:10px}}
.charts {{display:grid;grid-template-columns:1fr 1fr;gap:17px}}
.chart-card {{padding:10px;overflow:hidden}}
.note {{margin-top:20px;line-height:1.7}}
.note h2 {{margin-top:0}}
@media(max-width:850px) {{
  .stats {{grid-template-columns:1fr 1fr}}
  .charts {{grid-template-columns:1fr}}
}}
@media(max-width:480px) {{
  .stats {{grid-template-columns:1fr}}
}}
</style>
</head>
<body>
<div class="container">
  <header class="header">
    <div class="tag">GROUP 2 · MACHINE LEARNING · LAB 2</div>
    <h1>Phân tích dữ liệu doanh số (EDA)</h1>
    <p>Tập Train · {date_start} – {date_end}<br>
    Dữ liệu thực từ tập con cố định; không sử dụng nhãn Test.</p>
  </header>

  <div class="stats">
    <div class="stat"><small>Số dòng Train</small>
      <strong>{len(data):,}</strong></div>
    <div class="stat"><small>Số cửa hàng</small>
      <strong>{data["store_nbr"].nunique()}</strong></div>
    <div class="stat"><small>Nhóm sản phẩm</small>
      <strong>{data["family"].nunique()}</strong></div>
    <div class="stat"><small>Tỷ lệ sales = 0</small>
      <strong>{zero_rate:.1f}%</strong></div>
  </div>

  <main class="charts">
    {cards}
  </main>

  <section class="note">
    <h2>Thông tin và cách đọc báo cáo</h2>
    <p><b>Tổng sales trong Train:</b> {total_sales:,.2f}<br>
    <b>Nhóm hàng có tổng sales cao nhất:</b>
    {escape(str(top_family))}</p>
    <p>Biểu đồ 01–03 giúp xem xu hướng và so sánh quy mô.
    Biểu đồ 04 thể hiện mức trung bình mỗi bản ghi theo thứ.
    Biểu đồ 05 cho thấy phân phối và các bản ghi doanh số bằng 0.
    Biểu đồ 06 mô tả mối liên hệ quan sát được giữa khuyến mãi và
    doanh số, <b>không chứng minh quan hệ nhân quả</b>.</p>
    <p><b>Lưu ý:</b> Đây là phân tích mô tả tập Train.
    Các phép so sánh chưa kiểm soát khác biệt cửa hàng,
    nhóm hàng hoặc thời gian. Kết quả kiểm định mô hình
    được báo cáo riêng trong phần Evaluation.</p>
  </section>
</div>
</body>
</html>"""

    HTML_PATH.write_text(html, encoding="utf-8")
    return HTML_PATH


def main():
    data = prepare_data()

    print("=== LAB 2 - EXPLORATORY DATA ANALYSIS ===")
    print("Train rows:", len(data))
    print("Stores:", data["store_nbr"].nunique())
    print("Families:", data["family"].nunique())
    print(
        "Dates:",
        data["date"].min().date(),
        "->",
        data["date"].max().date(),
    )

    save_png_figures(data)
    charts = make_charts(data)
    output = create_html(data, charts)

    print("[OK] PNG figures:", FIGURES)
    print("[OK] HTML report:", output)


if __name__ == "__main__":
    main()
