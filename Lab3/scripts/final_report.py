"""Generate evidence-based report from actual clustering evaluation artifacts."""
from __future__ import annotations
from pathlib import Path
import pandas as pd


def _as_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Chưa có kết quả thực nghiệm._"
    cols = list(df.columns)
    safe = df.copy().fillna("N/A").astype(str).map(lambda x: x.replace("|", "/").replace("\n", " "))
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in safe.itertuples(index=False, name=None)]
    return "\n".join(lines)


def build_final_report(customers: pd.DataFrame, comparison: pd.DataFrame,
                       profiles: dict[str, pd.DataFrame], output_dir: Path,
                       image_dir: Path, scaling_note: str) -> Path:
    """Produce accurate, self-contained draft; do not invent model hyperparameters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LAB 3 – BÁO CÁO TỔNG HỢP (TẠO TỪ KẾT QUẢ THỰC TẾ)", "",
        "## 1. Bài toán", "",
        "- Customer Segmentation: phân cụm khách hàng dựa trên tuổi, thu nhập và điểm chi tiêu.",
        "- Image Segmentation: phân đoạn màu ảnh bằng K-Means (phần bổ sung).", "",
        "## 2. Dữ liệu – Role A", "",
        f"- Số khách hàng trong tập sạch: **{len(customers)}**.",
        "- Các đặc trưng phân cụm: `age`, `annual_income`, `spending_score`.",
        "- `customer_id` chỉ để đối chiếu, không dùng để tính khoảng cách.",
        "- Phương pháp kiểm tra thiếu/trùng/outliers: xem `Lab3/docs/design/DATA_PREPROCESSING.md`.", "",
        "## 3. Phương pháp – Role B/C", "",
        f"- Không gian dùng để đánh giá: {scaling_note}.",
        "- **Cần bổ sung sau khi xác nhận code B/C:** K của K-Means, `eps/min_samples` của DBSCAN, "
        "`linkage/n_clusters` của Hierarchical; thuật toán chuẩn hóa chính xác.",
        "- Nhãn cụm được tải từ CSV do B/C xuất, không tạo lại hay dự đoán giả.", "",
        "## 4. Bảng đánh giá – Role E", "", _as_markdown(comparison), "",
        "**Lưu ý:** Silhouette chỉ có nghĩa nếu có ít nhất 2 cụm và số cụm nhỏ hơn số mẫu. "
        "DBSCAN loại nhiễu (-1) khỏi Silhouette; vì vậy phải xem thêm số nhiễu và tỷ lệ bao phủ.", "",
        "## 5. Đặc điểm các nhóm khách hàng", "",
    ]
    for model, p in profiles.items():
        lines += [f"### {model}", "", _as_markdown(p), ""]
    lines += ["## 6. Phân đoạn ảnh – Role D", ""]
    found = sorted(x.name for x in image_dir.glob("*")
                   if x.is_file() and x.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}) if image_dir.exists() else []
    if found:
        lines += ["Các ảnh đã được cung cấp trong `Lab3/images/output/`:", ""]
        lines += [f"- `{name}`" for name in found]
        lines += ["", "Cần bổ sung nguồn ảnh, K và kích thước resize theo thông tin người D cung cấp."]
    else:
        lines += ["Chưa có ảnh kết quả của Role D tại `Lab3/images/output/`."]
    lines += ["", "## 7. Giới hạn và kết luận", "",
              "- Dataset nhỏ; không suy rộng kết quả thành kết luận kinh doanh chắc chắn.",
              "- Không chọn mô hình tối ưu chỉ từ Silhouette, nhất là khi tỷ lệ nhiễu khác nhau.",
              "- **Cần bổ sung kết luận cuối sau khi đối chiếu tham số và code thực tế B/C/D.**", ""]
    path = output_dir / "LAB3_REPORT_GENERATED.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
