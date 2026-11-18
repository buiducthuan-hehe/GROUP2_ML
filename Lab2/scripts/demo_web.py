"""Single-page Lab 2 demo: actual Train history, real ML prediction, Test check.
Run: python -m streamlit run Lab2/scripts/demo_web.py
"""
from __future__ import annotations
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from Lab2.config import STORES, FAMILIES, TEST_START, HORIZON, KEYS
from Lab2.paths import MODEL, REPORT, PREDICTIONS
from Lab2.data.scripts.feature_engineering import load_data, build_features

st.set_page_config(page_title="SmartSales | Lab 2", layout="wide", page_icon="📈")
st.markdown("""<style>
.block-container {max-width:1100px; padding-top:2rem;}
h1,h2,h3 {color:#173957;}
div.stButton > button {background:#176c73; color:white; border:0; border-radius:9px;}
</style>""", unsafe_allow_html=True)

st.title("📈 SmartSales — Dự báo doanh số")
st.caption("GROUP 2 · MACHINE LEARNING · LAB 2 | Dự báo 14 ngày dựa trên lịch sử trước 01/08/2017")
if not MODEL.is_file() or not REPORT.is_file():
    st.error("Chưa có model. Chạy: python -m Lab2.scripts.training")
    st.stop()

@st.cache_resource
def get_model(path: str, changed: int):
    return joblib.load(path)  # Model generated locally, not an uploaded .joblib.

@st.cache_data
def get_train():
    return load_data("train")

model = get_model(str(MODEL), MODEL.stat().st_mtime_ns)
train = get_train()
report = json.loads(REPORT.read_text(encoding="utf-8"))
col_left, col_right = st.columns([1, 2], gap="large")
with col_left:
    st.subheader("1. Thông tin đầu vào")
    store = st.selectbox("Cửa hàng", STORES, format_func=lambda i: f"Cửa hàng {i:02d}")
    family = st.selectbox("Nhóm sản phẩm", FAMILIES)
    promotion = st.number_input("Số lượng khuyến mãi mỗi ngày (giả định)", min_value=0, max_value=10000, value=0, step=1)
    run = st.button("Dự báo 14 ngày", type="primary", width="stretch")
    st.caption("Kỳ dự báo cố định: 01–14/08/2017. Không thể đổi ngày tùy ý với mô hình đã Train.")

if "selection" not in st.session_state:
    st.session_state.selection = (STORES[0], FAMILIES[0], 0)
if run:
    st.session_state.selection = (int(store), str(family), int(promotion))
sel_store, sel_family, sel_promo = st.session_state.selection
future_dates = pd.date_range(TEST_START, periods=HORIZON)
target = pd.DataFrame({"date": future_dates, "store_nbr": sel_store,
                       "family": sel_family, "onpromotion": sel_promo})
X = build_features(target, train.loc[train["date"] < TEST_START], TEST_START)
pred = np.maximum(0, model.predict(X))
known = train.loc[(train["store_nbr"] == sel_store) &
                  (train["family"] == sel_family) &
                  (train["date"].between(TEST_START-pd.Timedelta(days=14),
                                         TEST_START-pd.Timedelta(days=1)))].sort_values("date")
if len(known) != 14:
    st.error("Missing 14 historical days for this series")
    st.stop()
with col_right:
    st.subheader("2. Kết quả dự báo")
    a, b, c = st.columns(3)
    a.metric("Tổng 14 ngày", f"{pred.sum():,.1f}")
    b.metric("Trung bình/ngày", f"{pred.mean():,.1f}")
    c.metric("14 ngày đã biết", f"{known['sales'].sum():,.1f}")
    st.info("Kết quả từ mô hình đã Train. Không sử dụng doanh số Test để tạo đầu vào dự báo.")

prediction_tab, validation_tab = st.tabs(["📈 Dự báo 14 ngày", "🧪 Kiểm chứng trên Test"])
with prediction_tab:
    st.subheader(f"Cửa hàng {sel_store:02d} · {sel_family}")
    fig, ax = plt.subplots(figsize=(11, 4))
    hist_dates = known["date"].tolist()
    hist_sales = known["sales"].to_numpy(dtype=float)
    ax.plot(hist_dates, hist_sales, marker="o", markersize=3, label="Lịch sử đã biết")
    # A connecting line segment is for display only; no prediction is changed.
    ax.plot([hist_dates[-1], *future_dates], [hist_sales[-1], *pred],
            marker=".", markersize=3, label="Dự báo ML")
    ax.axvline(TEST_START, linestyle="--", alpha=.6, color="grey")
    ax.grid(alpha=.2)
    ax.legend(loc="best")
    ax.set_ylabel("Doanh số")
    fig.autofmt_xdate()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Dự báo được nối với ngày lịch sử cuối để dễ nhìn; điểm 01/08 trở đi là dự đoán thật. Đường phẳng vẫn có thể xảy ra nếu mô hình cho các ngày cùng một giá trị.")
    table = pd.DataFrame({"Ngày": future_dates.strftime("%d/%m/%Y"),
                          "Dự báo doanh số": np.round(pred, 2)})
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Tải dự báo CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="lab2_forecast.csv", mime="text/csv")

with validation_tab:
    st.subheader("Dự đoán so với doanh số thực tế trên Test nội bộ")
    if not PREDICTIONS.is_file() or report.get("test") is None:
        st.warning("Chạy python -m Lab2.scripts.evaluate để tạo kết quả Test.")
    else:
        compare = pd.read_csv(PREDICTIONS, parse_dates=["date"])
        compare = compare.loc[(compare["store_nbr"] == sel_store) &
                              (compare["family"] == sel_family)].sort_values("date")
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(compare["date"], compare["actual_sales"], marker="o", label="Thực tế Test")
        ax.plot(compare["date"], compare["predicted_sales"], marker="o", label="ML dự đoán")
        ax.grid(alpha=.2)
        ax.legend()
        ax.set_ylabel("Doanh số")
        fig.autofmt_xdate()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        score = report["test"]
        a, b, c = st.columns(3)
        a.metric("Test MAE (toàn bộ tập)", f"{score['model']['mae']:.2f}")
        b.metric("Test RMSE (toàn bộ tập)", f"{score['model']['rmse']:.2f}")
        c.metric("Baseline 7 ngày RMSE", f"{score['baseline_7d']['rmse']:.2f}")
        st.caption("Tab này chỉ đối chiếu với nhãn Test để đánh giá; số thực tế không đi vào mô hình dự đoán. Đây là đánh giá hồi cứu vì Test từng được xem trong giai đoạn thí nghiệm cũ.")
        st.dataframe(compare[["date", "actual_sales", "predicted_sales", "baseline_7d"]],
                     use_container_width=True, hide_index=True)

with st.expander("Mô hình và quy trình Lab 2"):
    st.write(f"Mô hình được chọn theo CV: **{report['selected_model']}**; "
             f"CV RMSE: **{report['selected_cv_rmse']:.2f}**; "
             f"Baseline CV RMSE: **{report['baseline_cv_mean_rmse']:.2f}**.")
    st.write("Luồng: Chuẩn bị dữ liệu → Historical Features → 3-Fold CV → Train Final → Test → Demo.")
