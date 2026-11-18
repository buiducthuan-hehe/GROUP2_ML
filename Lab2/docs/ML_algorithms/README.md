# Bốn thuật toán hồi quy đã triển khai trong Lab 2

Các file `.py` thực thi thực tế ở `Lab2/model/algorithms/`. Các thuật toán là bản tự viết của nhóm; thư viện scikit-learn dùng cho Pipeline, chuẩn hóa, One-Hot, chỉ số đánh giá.

| Thuật toán | Vai trò | Cấu hình thí nghiệm | Điểm cần nhớ |
|---|---|---|---|
| Linear Regression | Tìm quan hệ tuyến tính giữa X và y | 100 epochs, LR=0.1 | Cần chuẩn hóa đặc trưng số |
| Decision Tree | Cây quy tắc chia dữ liệu để dự đoán | max_depth=6 | Nhiều ngày có thể chung một nút lá |
| Random Forest | Trung bình kết quả nhiều cây | 5 cây, max_depth=6 | Giảm phụ thuộc một cây riêng |
| Gradient Boosting | Cộng nhiều cây để sửa sai số dần | 8 cây, max_depth=3 | Dễ quá khớp nếu cấu hình không phù hợp |

Không lựa chọn thuật toán theo cảm giác hoặc biểu đồ đẹp. Chạy `python -m Lab2.scripts.training`, xem `Lab2/report/eval_result/lab2_results.json` để biết mô hình nào được chọn theo CV RMSE trên **bộ dữ liệu mới 36 chuỗi**.
