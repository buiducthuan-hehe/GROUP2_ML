# Lab 2 — Predicting Product Sales

Bài Lab của Group 2: dự báo doanh số cho **6 cửa hàng × 6 nhóm sản phẩm** trong **14 ngày**. Luồng làm giống Lab 1: Data → Preprocessing/Features → Train → Evaluate → Demo.

## Chạy từ thư mục gốc `GROUP2_ML_LAB2`

```powershell
python -X utf8 -m Lab2.data.scripts.data_preprocessing
python -m pytest Lab2/tests -q
python -X utf8 -m Lab2.data.scripts.eda
python -X utf8 -m Lab2.scripts.training
python -X utf8 -m Lab2.scripts.evaluate
python -m streamlit run Lab2/scripts/demo_web.py
```

Cài gói nếu cần: `python -m pip install pandas numpy scikit-learn matplotlib joblib pytest streamlit`.

## File nào làm gì?

| Nhóm | File chính | Ý nghĩa |
|---|---|---|
| Data | `data/scripts/data_collection.py` | Thu thập dữ liệu gốc (giữ nguyên từ project) |
| Data | `data/scripts/data_preprocessing.py` | Chọn tập con cố định, lưu dưới `data/processed/` |
| EDA | `data/scripts/eda.py` | 2 biểu đồ mô tả dữ liệu Train |
| Features | `data/scripts/feature_engineering.py` | 8 đặc trưng số + mã hóa cửa hàng, nhóm hàng; dùng chung mọi bước |
| Algorithms | `model/algorithms/*.py` | 4 thuật toán tự viết, không sửa logic |
| Training | `scripts/training.py` | 3 Fold thời gian, chọn mô hình theo RMSE, Fit Final |
| Evaluation | `scripts/evaluate.py` | So sánh trên Test 14 ngày với Baseline 7 ngày |
| Demo | `scripts/demo_web.py` | Xem dự báo thật và đánh giá Test |
| Tests | `tests/` | Kiểm tra thuật toán và chống data leakage |

## Dữ liệu và cách chia

- **Tập con:** stores 1–6, `GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`, `BREAD/BAKERY`.
- **Train:** 01/03–31/07/2017; **Test:** 01–14/08/2017 (giữ nguyên chia theo thời gian của project nguồn).
- **Validation:** 3 đợt 14 ngày bắt đầu 20/06, 04/07 và 18/07/2017, mỗi đợt chỉ train trên các đợt cũ hơn.
- Đặc trưng lịch sử dựa trên doanh số 14 ngày **trước** ngày bắt đầu dự báo; không xem doanh số trong 14 ngày cần dự báo.
- Tập Test nội bộ đã được kiểm tra ở các thí nghiệm trước, nên ghi nhận là *đánh giá hồi cứu*, không nói là Test hoàn toàn chưa từng xem.

## Kết quả thực nghiệm

Thí nghiệm sử dụng tập dữ liệu gồm **6 cửa hàng × 6 nhóm sản phẩm**, tương ứng 36 chuỗi doanh số.

- **Train:** 5.508 dòng.
- **Test:** 504 dòng.
- **Validation:** 3 Fold theo thời gian.
- **Thuật toán:** Linear Regression, Decision Tree, Random Forest và Gradient Boosting.

Mô hình được lựa chọn là **Random Forest**, dựa trên RMSE trung bình thấp nhất trên ba Fold Validation.

| Chỉ số | Kết quả |
|---|---:|
| Validation CV RMSE | 375,34 |
| Test MAE | 307,22 |
| Test RMSE | 501,82 |
| Test R² | 0,9415 |
| Baseline 7 ngày Test RMSE | 582,97 |

Trên tập Test nội bộ, Random Forest giảm RMSE khoảng **13,9%** so với Baseline 7 ngày.

Kết quả chỉ phản ánh tập dữ liệu được chọn trong bài Lab. Vì Test nội bộ đã từng được xem ở các thí nghiệm trước, đây là kết quả đánh giá hồi cứu, không phải đánh giá hoàn toàn độc lập trên dữ liệu chưa từng được xem.

Tài liệu: `docs/design/`, `docs/lab/`, `docs/ML_algorithms/`.
