"""Giao diện Streamlit cho Lab 1: phân loại email Spam/Ham.

Chạy ở thư mục gốc GROUP2_ML:
    python -m streamlit run Lab1/scripts/demo_web.py

Mô hình cần được huấn luyện và lưu trước bằng Lab1/scripts/training.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NEW_MODEL = ROOT / "Lab1" / "report" / "custom_algorithms_result" / "spam_model.joblib"
OLD_MODEL = ROOT / "Lab1" / "model" / "saved_models" / "spam_model.joblib"

st.set_page_config(page_title="GROUP2 • Email Spam Detector", page_icon="📨", layout="centered")
st.markdown("""
<style>
.stApp {background:linear-gradient(150deg,#071421 0%,#10273c 55%,#081827 100%);color:#f1f7ff}
.block-container {max-width: 900px; padding-top: 2.5rem; padding-bottom: 3rem}
.hero {background:linear-gradient(112deg,#123e55,#164f61 58%,#11334a);border:1px solid #367280;border-radius:22px;padding:28px 30px;margin-bottom:20px}
.eyebrow {color:#87ece1;font-size:.81rem;letter-spacing:.17em;font-weight:700}
.hero h1 {color:#fff;font-size:2.35rem;line-height:1.15;margin:10px 0 12px}
.hero p {color:#cbdee8;margin:0}
.result {border-radius:17px;padding:24px;margin:17px 0;font-size:1.14rem}
.spam {background:#3f202e;border:1px solid #fb8ca5;color:#ffe9ef}
.ham {background:#123f38;border:1px solid #65e0bb;color:#e6fff6}
.muted {color:#b1c9d8;font-size:.9rem}
.stTextArea textarea {font-size:1rem;line-height:1.6}
</style>
""", unsafe_allow_html=True)

st.markdown("""<section class='hero'>
<div class='eyebrow'>GROUP2_ML / LAB 1 / MACHINE LEARNING</div>
<h1>📨 Email Spam Detector</h1>
<p>Nhập nội dung email để mô hình Machine Learning phân loại thư rác (Spam) hay thư bình thường (Ham).</p>
</section>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Cấu hình")
    st.caption("Chọn mô hình đã huấn luyện, không train lại trong Demo.")
    choices = {
        "Bản thuật toán tự viết (khuyến nghị)": NEW_MODEL,
        "Bản model cũ": OLD_MODEL,
    }
    choice = st.radio("Nguồn model", options=list(choices), index=0)
    model_path = choices[choice]
    st.write("**Model:**", str(model_path.relative_to(ROOT)))
    st.write("**Trạng thái:**", "✅ Có file" if model_path.is_file() else "❌ Chưa có file")
    st.divider()
    st.info("Đây là Demo phục vụ học tập. Mô hình có thể dự đoán sai; không nên dùng để tự động xóa email quan trọng.")

@st.cache_resource(show_spinner="Đang nạp mô hình đã huấn luyện...")
def load_model(path: str, stamp: int):
    # joblib là định dạng pickle: chỉ mở model do chính nhóm tạo và tin cậy.
    return joblib.load(path)

if not model_path.is_file():
    st.error("Chưa tìm thấy mô hình ở đường dẫn đã chọn. Hãy chọn 'Bản model cũ' hoặc train để tạo model mới.")
    st.code(str(model_path), language="text")
    st.stop()

try:
    model = load_model(str(model_path), model_path.stat().st_mtime_ns)
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    st.caption(f"✅ Đã tải model · Thuật toán: {type(clf).__name__} · Nguồn: {choice}")
except Exception as exc:
    st.error("Không thể tải mô hình. Hãy bảo đảm môi trường đã cài đầy đủ thư viện và code class tương ứng.")
    with st.expander("Xem lỗi kỹ thuật"):
        st.exception(exc)
    st.stop()

if "email" not in st.session_state:
    st.session_state.email = ""
if "result" not in st.session_state:
    st.session_state.result = None

samples = {
    "Tự nhập": None,
    "Ví dụ Spam": "Congratulations! You won a free prize. Claim your reward now!",
    "Ví dụ Ham": "Hi team, please join our project meeting tomorrow at 9 AM.",
}
st.subheader("✉️ Nội dung email cần kiểm tra")
example = st.selectbox("Chọn ví dụ hoặc tự nhập", options=list(samples))
if samples[example] is not None and st.session_state.get("last_example") != example:
    st.session_state.email = samples[example]
    st.session_state.result = None
elif example == "Tự nhập" and st.session_state.get("last_example") != example:
    st.session_state.result = None
st.session_state.last_example = example

with st.form("predict_form", clear_on_submit=False):
    email = st.text_area("Dán nội dung email vào đây", value=st.session_state.email,
                         height=240, placeholder="Ví dụ: Congratulations! You won a free prize...",
                         help="Có thể nhập email nhiều dòng; không cần dùng dấu nháy ba như trong Python.")
    submitted = st.form_submit_button("🔍 Phân loại email", type="primary", use_container_width=True)

if submitted:
    st.session_state.email = email
    if not email.strip():
        st.session_state.result = None
        st.warning("Bạn hãy nhập nội dung email trước khi phân loại.")
    else:
        try:
            label = model.predict([email])[0]
            # Nhãn của bài Lab: 0 = Ham, 1 = Spam.
            if int(label) not in (0, 1):
                raise ValueError(f"Nhãn trả về ngoài phạm vi 0/1: {label!r}")
            st.session_state.result = int(label)
        except Exception as exc:
            st.session_state.result = None
            st.error("Dự đoán thất bại. Hãy xem lỗi kỹ thuật và kiểm tra Pipeline/model.")
            with st.expander("Xem lỗi kỹ thuật"):
                st.exception(exc)

if st.session_state.result is not None:
    if st.session_state.result == 1:
        st.markdown("<div class='result spam'><strong>🚨 KẾT QUẢ: SPAM</strong><p>Email có dấu hiệu là thư rác theo mô hình phân loại.</p></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result ham'><strong>✅ KẾT QUẢ: HAM</strong><p>Model dự đoán đây là email bình thường.</p></div>", unsafe_allow_html=True)
    st.caption("Đây là dự đoán của mô hình, không phải kết luận chắc chắn. Không hiển thị phần trăm 'độ tin cậy' vì điểm của ComplementNB tự viết chưa được hiệu chỉnh thành xác suất.")

st.divider()
with st.expander("🧠 Mô hình dự đoán như thế nào?"):
    st.markdown("""1. Nhận văn bản email mới từ ô nhập.
2. **Pipeline** áp dụng TF-IDF đã học khi Training để chuyển văn bản thành vector số.
3. **Class thuật toán tự viết** dùng các tham số đã học để dự đoán nhãn.
4. Hiển thị **Spam (1)** hoặc **Ham (0)**. Không cần huấn luyện lại mỗi email.""")
st.markdown("<div class='muted'>GROUP2_ML · Lab 1 · Supervised Learning / Binary Classification · Chạy cục bộ trên máy</div>", unsafe_allow_html=True)
