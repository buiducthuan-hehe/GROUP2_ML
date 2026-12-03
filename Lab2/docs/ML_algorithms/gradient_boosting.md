# GRADIENT BOOSTING REGRESSOR (TĂNG CƯỜNG GRADIENT HỒI QUY)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, thuộc nhóm **Ensemble Learning (Học tổ hợp)** cho bài toán hồi quy.
- Dùng để dự đoán **giá trị số**, ví dụ doanh số bán hàng.
- **Bản chất:** Xây dựng **nhiều cây theo thứ tự**; cây mới học cách điều chỉnh **sai số còn lại** của mô hình trước để dự đoán chính xác hơn.

**Ví dụ:** Mô hình đầu dự đoán 80 sản phẩm nhưng thực tế là 100 → các cây sau học cách điều chỉnh phần sai lệch này.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Đặc trưng như giá bán, mức giảm giá, ngày trong tuần.
- **y_train:** Doanh số thực tế.
- **X_new:** Đặc trưng của mẫu mới cần dự đoán.

**Chú thích:**
- **Residual:** Sai số còn lại giữa giá trị thực tế và giá trị dự đoán.
- **Base Prediction:** Dự đoán khởi đầu, thường là trung bình **y_train** khi dùng Squared Error.
- **Weak Learner:** Mô hình đơn giản, ở đây thường là cây quyết định nhỏ.
- **Boosting:** Kết hợp các mô hình huấn luyện **tuần tự**, mô hình sau cải thiện mô hình trước.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học dự đoán ban đầu và một chuỗi cây dùng để điều chỉnh sai số qua từng vòng.
- **Inference:** Cộng dự đoán ban đầu với phần điều chỉnh từ các cây (theo **learning_rate**) để trả về **giá trị số**.

**Ví dụ:** Dự đoán đầu = 80, phần điều chỉnh sau khi nhân learning rate = 15 → dự đoán mới = **95 sản phẩm**.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Khởi tạo dự đoán bằng **trung bình doanh số** trên tập train (với Squared Error).
2. Tính **Residual = y_thực_tế − y_dự_đoán**.
3. Huấn luyện một **Decision Tree Regressor** để dự đoán Residual.
4. Cập nhật dự đoán: cộng thêm phần cây mới dự đoán, đã nhân với **learning_rate**.
5. Tính lại Residual và tiếp tục huấn luyện cây tiếp theo.
6. Lặp qua **n_estimators** cây; dùng tổng các bước điều chỉnh để dự đoán dữ liệu mới.

**Công thức sai số còn lại:**

\[
r_i=y_i-\hat{y}_i
\]

**Công thức cập nhật dự đoán:**

\[
\hat{y}^{(m)}(x)=\hat{y}^{(m-1)}(x)+\eta\,h_m(x)
\]

Trong đó:
- **r_i:** Sai số còn lại của mẫu thứ i.
- **η (eta):** Learning Rate, điều chỉnh độ lớn của mỗi bước học.
- **h_m(x):** Dự đoán sai số của cây thứ m.
- **ŷ⁽ᵐ⁾:** Dự đoán sau khi bổ sung cây thứ m.

**Lưu ý:** Với **Squared Error**, việc cây học Residual tương ứng với hướng giảm Loss; các hàm Loss khác có thể dùng **negative gradient** thay vì Residual trực tiếp.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn là **giá trị số**.
- Phù hợp với dữ liệu có quan hệ **phi tuyến**, đặc biệt khi một cây đơn lẻ chưa dự đoán đủ tốt.
- Các đặc trưng cần có định dạng phù hợp với cây quyết định của nhóm.
- Có thể bị **Overfitting** nếu huấn luyện quá nhiều cây hoặc các cây quá sâu.

## 6. EVALUATION – ĐÁNH GIÁ
- **MAE:** Sai số tuyệt đối trung bình giữa dự đoán và thực tế.
- **MSE:** Bình phương sai số trung bình; cũng là Loss thường dùng cho bài toán này.
- **RMSE:** Căn bậc hai của MSE, có cùng đơn vị doanh số.
- **R²:** Mức độ giải thích biến thiên của doanh số.
- **MAPE:** Sai số phần trăm trung bình; cần xử lý trường hợp giá trị thực tế bằng 0.

**Lưu ý:** Theo dõi cả sai số **Train/Test**; nếu Train tốt nhưng Test kém, mô hình có thể quá khớp.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Dự đoán khởi đầu và các cây đã học cách điều chỉnh sai số.
- **Hyperparameter `n_estimators`:** Số cây được thêm lần lượt (trong ảnh code Lab 2 mặc định là **30**).
- **Hyperparameter `learning_rate`:** Hệ số nhân với dự đoán của cây mới (trong ảnh là **0.1**).
- **Hyperparameter `max_depth`:** Độ sâu tối đa của từng cây (trong ảnh là **3**).
- **Hyperparameter `min_samples_split` / `min_samples_leaf`:** Điều kiện tối thiểu khi chia nút.
- **Residual:** Phần sai số còn lại mà cây sau cố gắng học.
- **Khác Random Forest:** Random Forest xây nhiều cây tương đối độc lập rồi lấy **trung bình**; Gradient Boosting xây cây **tuần tự** và **cộng các phần điều chỉnh**.
