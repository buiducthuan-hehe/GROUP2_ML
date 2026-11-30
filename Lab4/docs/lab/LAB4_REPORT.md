# BÁO CÁO LAB 4 — DỰ ĐOÁN GIÁ NHÀ BẰNG MULTILAYER PERCEPTRON

**Nhóm:** GROUP2_ML  
**Bài toán:** Supervised Learning — Regression  
**Dữ liệu:** Boston Housing (OpenML, version 1)  
**Kết quả:** lần chạy From Scratch do nhóm cung cấp ngày 30/11/2026.

## 1. Mục tiêu và yêu cầu bài toán

- Dự đoán giá trị nhà trung vị (MEDV) từ 13 đặc trưng dạng số.
- Tự xây dựng Linear Regression, Decision Tree Regression, Random Forest Regression và Multilayer Perceptron (MLP) bằng NumPy.
- Huấn luyện trên cùng tập Train, đánh giá trên cùng tập Test bằng MAE, MSE, RMSE và R².
- Trình bày kết quả bằng báo cáo HTML, biểu đồ và giao diện dự đoán.

**Input:** ma trận X chứa các đặc trưng. **Output:** vector giá dự đoán, đơn vị nghìn USD theo dữ liệu lịch sử. Đây là bài toán hồi quy vì đầu ra là giá trị số, không phải nhãn phân loại.

## 2. Kiến trúc và luồng xử lý

```mermaid
flowchart TD
 A[Boston Housing] --> B[Data Collection]
 B --> C[Split Train Validation Test]
 C --> D[StandardScaler fit trên Train]
 D --> E[Training 4 mô hình]
 E --> F[Lưu model và scaler]
 F --> G[Predict trên Test]
 G --> H[Metrics và biểu đồ]
 B --> I[EDA và data.html]
 H --> J[evaluation.html]
 F --> K[Streamlit Demo]
```

| Thành phần | File / thư mục | Vai trò |
|---|---|---|
| Cấu hình | `config.py`, `paths.py` | Tham số chung và đường dẫn |
| Dữ liệu | `data/scripts/` | Tải, chia tập, chuẩn hóa, EDA |
| Lý thuyết | `docs/ML_algorithms/` | Công thức và cách hoạt động |
| Thuật toán | `model/algorithms/` | Tự triển khai fit và predict |
| Huấn luyện | `scripts/training.py` | Huấn luyện, lưu mô hình |
| Đánh giá | `scripts/evaluate.py` | Dự đoán, metrics, biểu đồ |
| Demo | `scripts/demo_web.py` | Nhập đặc trưng và dự đoán |
| Kiểm thử | `tests/` | Kiểm tra dữ liệu, mô hình, gradient, metrics |
| Điều phối | `main.py` | Chạy pipeline |

## 3. Data Collection — Thu thập dữ liệu

File: `data/scripts/data_collection.py`, hàm `collect()`.

Dữ liệu được tải bằng `fetch_openml(name='boston', version=1, as_frame=True)` nếu chưa có `data/raw/boston.csv`. Cách tải này thay thế `load_boston()` trong đề bài. Các cột được chuyển sang dạng số; chương trình kiểm tra kích thước, cột MEDV và giá trị thiếu. Kết quả chạy: (506, 14), bao gồm 13 đặc trưng và một biến mục tiêu; kiểm tra thiếu dữ liệu đã qua vì pipeline chạy thành công. Số dòng trùng cần đọc từ data.html, không suy đoán.

| Cột | Ý nghĩa |
|---|---|
| CRIM | Tỷ lệ tội phạm bình quân đầu người |
| ZN | Tỷ lệ đất ở dành cho lô lớn |
| INDUS | Tỷ lệ diện tích kinh doanh phi bán lẻ |
| CHAS | Chỉ báo giáp sông Charles |
| NOX | Nồng độ oxit nitơ |
| RM | Số phòng trung bình |
| AGE | Tỷ lệ nhà do chủ sở hữu sử dụng xây trước 1940 |
| DIS | Khoảng cách có trọng số tới các trung tâm việc làm |
| RAD | Chỉ số tiếp cận đường cao tốc |
| TAX | Thuế bất động sản |
| PTRATIO | Tỷ lệ học sinh trên giáo viên |
| B | Biến lịch sử liên quan đến chủng tộc, có vấn đề đạo đức |
| LSTAT | Chỉ số địa vị kinh tế xã hội theo định nghĩa lịch sử |
| MEDV | Giá trị nhà trung vị, nghìn USD (target) |

**Giới hạn:** dữ liệu lịch sử có các biến mang định kiến xã hội, không dùng mô hình để định giá nhà thực tế. MEDV là giá trị trung vị của khu vực, không phải giá giao dịch của từng căn nhà.

## 4. Data Preprocessing — Tiền xử lý

File: `data/scripts/data_preprocessing.py`.

1. Tách X bằng cách bỏ MEDV; y lấy từ MEDV.
2. Chia Test 20% với random_state=42.
3. Chia 20% phần còn lại làm Validation, cùng seed.
4. Fit StandardScaler trên Train, dùng scaler đó transform Train, Validation và Test.
5. Lưu `data/processed/split.npz` và `model/saved_models/scaler.joblib`.

| Tập | X | y | Mục đích |
|---|---|---|---|
| Train | (323,13) | (323,) | Học tham số cả 4 mô hình |
| Validation | (81,13) | (81,) | Theo dõi MLP |
| Test | (102,13) | (102,) | Đánh giá cuối cùng |

$$z=\frac{x-\mu_{train}}{\sigma_{train}}$$

Trong đó x là giá trị ban đầu, μ và σ là trung bình và độ lệch chuẩn học trên Train. Không fit scaler trên Test để tránh Data Leakage. Biến y giữ nguyên đơn vị. Các đặc trưng có thang đo khác nhau nên chuẩn hóa hữu ích đặc biệt với MLP.

## 5. Biểu diễn dữ liệu và đặc trưng

Mỗi mẫu là vector 13 chiều. Toàn bộ đặc trưng gốc được giữ lại, không tạo đặc trưng mới, không PCA, không One-Hot Encoding. CHAS vốn là biến chỉ báo số. Mỗi hàng X tương ứng với một giá trị y; một mẫu mới trong demo có shape (1,13). Thứ tự cột phải trùng với scaler đã huấn luyện.

## 6. EDA và báo cáo `data.html`

File: `data/scripts/eda.py`, hàm `eda()`.

| Nội dung | Câu hỏi được trả lời | Cách đọc |
|---|---|---|
| Rows / Features | Có bao nhiêu mẫu và đặc trưng? | 506 mẫu, 13 đặc trưng |
| Missing / Duplicates | Dữ liệu có thiếu hoặc trùng? | Đọc số đếm trong HTML |
| Target distribution | Giá nhà tập trung ở khoảng nào? | Histogram 25 bins của MEDV |
| describe() | Đặc trưng có thang đo và phân bố thế nào? | count, mean, std, min, quartiles, max |

![Phân phối MEDV](../../images/output/target_distribution.png)

**Lưu ý phương pháp:** EDA hiện dùng toàn bộ dữ liệu để mô tả, bao gồm Test. Không có bước chọn đặc trưng hoặc chỉnh tham số dựa trên EDA trong pipeline hiện tại. Để quy trình đánh giá chặt chẽ hơn, có thể giới hạn EDA dùng cho quyết định mô hình ở Train. Chưa có ảnh HTML thực tế để kết luận vùng giá tập trung hay số mẫu trùng.

## 7. Các thuật toán From Scratch

### 7.1. Linear Regression

Lý thuyết: [linear_regression.md](../ML_algorithms/linear_regression.md). Code: `model/algorithms/linear_regression.py`.

$$\hat y=Xw+b$$
$$A=[\mathbf{1},X],\quad \theta=A^+y$$

`fit()` thêm cột 1, tính giả nghịch đảo bằng NumPy SVD, tách bias và 13 trọng số. `predict()` nhân đặc trưng với trọng số và cộng bias. Không dùng Gradient Descent; không có learning rate hoặc epochs.

### 7.2. Decision Tree Regression

Lý thuyết: [decision_tree.md](../ML_algorithms/decision_tree.md). Code: `model/algorithms/decision_tree.py`.

$$SSE(S)=\sum_{i\in S}(y_i-\bar y_S)^2$$

`_best_split()` sắp xếp từng đặc trưng, xét ngưỡng giữa hai giá trị khác nhau và chọn phép chia giảm tổng SSE hai nút con. Tổng tích lũy giúp tính SSE hiệu quả. `_grow()` xây cây đệ quy, dừng khi đạt giới hạn độ sâu, không đủ mẫu hoặc không có phép chia tốt hơn. Nút lá lưu trung bình y. `_predict_one()` duyệt các nhánh; `predict()` thực hiện cho nhiều mẫu.

Tham số: max_depth=8, min_samples_split=10, min_samples_leaf=5, max_features=None, random_state=42.

### 7.3. Random Forest Regression

Lý thuyết: [random_forest.md](../ML_algorithms/random_forest.md). Code: `model/algorithms/random_forest.py`.

`fit()` tạo 100 tập Bootstrap lấy mẫu có hoàn lại, xây từng MyDecisionTreeRegressor. Mỗi nút xét ngẫu nhiên floor(sqrt(13))=3 đặc trưng. Các cây sử dụng giới hạn độ sâu và số mẫu như Decision Tree. `predict()` lấy trung bình dự đoán:

$$\hat y=\frac{1}{T}\sum_{t=1}^T h_t(x)$$

T=100, h_t là dự đoán của cây thứ t. Kết hợp nhiều cây giúp giảm phương sai so với một cây đơn lẻ, nhưng không đảm bảo luôn tốt hơn.

### 7.4. Multilayer Perceptron (MLP)

Lý thuyết: [mlp.md](../ML_algorithms/mlp.md). Code: `model/algorithms/mlp.py`.

| Lớp | Neuron | Activation | Tham số |
|---|---:|---|---:|
| Input | 13 | — | 0 |
| Hidden 1 | 32 | ReLU | 448 |
| Hidden 2 | 16 | ReLU | 528 |
| Output | 1 | Linear | 17 |
| Tổng | | | 993 |

`__init__()` khởi tạo W theo phân phối chuẩn với độ lệch chuẩn sqrt(2/fan_in), bias bằng 0. `_forward()` tính lần lượt Z=AW+b, áp dụng ReLU ở hai lớp ẩn; lớp cuối trả về giá trị tuyến tính.

$$ReLU(z)=\max(0,z)$$
$$L=\frac1m\sum_{i=1}^m(\hat y_i-y_i)^2$$

`_backward()` bắt đầu từ đạo hàm MSE 2(ŷ−y)/m, tính gradient trọng số và bias theo quy tắc dây chuyền. Đạo hàm ReLU được chọn bằng 1 khi Z>0, ngược lại bằng 0.

`fit()` xáo trộn dữ liệu mỗi epoch, chia mini-batch, gọi forward/backward và cập nhật tham số bằng Adam tự triển khai:

$$m_t=0.9m_{t-1}+0.1g_t,\qquad v_t=0.999v_{t-1}+0.001g_t^2$$
$$\hat m_t=m_t/(1-0.9^t),\qquad \hat v_t=v_t/(1-0.999^t)$$
$$\theta_t=\theta_{t-1}-0.001\frac{\hat m_t}{\sqrt{\hat v_t}+10^{-8}}$$

`predict()` chỉ thực hiện forward, không cập nhật trọng số. `count_params()` đếm số phần tử W và b.

## 8. Training — Huấn luyện

File: `scripts/training.py`. Cả bốn mô hình học trên 323 mẫu Train. MLP sử dụng thêm 81 mẫu Validation để ghi lịch sử đánh giá, không dùng chúng để cập nhật gradient.

| Tham số MLP | Giá trị |
|---|---|
| Epochs | 100 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam tự triển khai |
| Loss | MSE |
| Seed | 42 |

Mỗi epoch có 11 batch (10 batch đủ 32 mẫu và 1 batch 3 mẫu). Lưu 4 model `.joblib` và `training_history.csv` gồm loss, mae, val_loss, val_mae. Không sử dụng Keras hay mô hình hồi quy có sẵn của sklearn trong bản From Scratch.

| Epoch | Train MSE | Validation MSE |
|---:|---:|---:|
| 1 | 473.9964 | 462.0092 |
| 10 | 142.5735 | 130.4227 |
| 20 | 30.8214 | 37.1760 |
| 40 | 18.4437 | 25.0703 |
| 60 | 15.0898 | 21.6654 |
| 80 | 13.0381 | 19.7019 |
| 100 | 11.4785 | 17.8460 |

![MLP Loss](../../images/output/loss_history.png)
![MLP MAE](../../images/output/mae_history.png)

Cả Train và Validation MSE đều giảm tại các mốc được cung cấp. Khoảng cách cuối kỳ cho thấy sai số trên dữ liệu chưa dùng để học lớn hơn Train; chưa đủ căn cứ để khẳng định hoàn toàn không overfitting. Code vẽ trục epoch theo chỉ số bắt đầu từ 0.

## 9. Evaluation — Đánh giá

File: `scripts/evaluate.py`. Tải từng model, dự đoán trên cùng 102 mẫu Test, tính chỉ số và sắp xếp theo MSE.

$$MAE=\frac1n\sum |y_i-\hat y_i|$$
$$MSE=\frac1n\sum (y_i-\hat y_i)^2,\quad RMSE=\sqrt{MSE}$$
$$R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$$

MAE và RMSE có đơn vị nghìn USD; MSE có đơn vị bình phương nghìn USD; R² không có đơn vị và không phải Accuracy. Với cùng tập Test có phương sai khác 0, MSE nhỏ hơn tương ứng R² lớn hơn.

### 9.1. Kết quả thực nghiệm

Các số liệu dưới đây được ghi từ Terminal của nhóm, không phải kết quả giả lập.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Random Forest | 2.240183 | 14.765014 | 3.842527 | 0.798660 |
| MLP | 2.551724 | 14.809923 | 3.848366 | 0.798048 |
| Decision Tree | 2.848078 | 20.558324 | 4.534129 | 0.719661 |
| Linear Regression | 3.225382 | 25.102077 | 5.010197 | 0.657701 |

### 9.2. Phân tích

- Random Forest đứng đầu cả bốn chỉ số trong lần chạy này. MAE khoảng 2.24 nghìn USD trên dữ liệu lịch sử.
- MLP đứng thứ hai, MSE chỉ cao hơn Random Forest khoảng 0.0449 (xấp xỉ 0.30% so với MSE Random Forest). Chênh lệch R² chỉ khoảng 0.000612; không đủ bằng chứng để kết luận Random Forest vượt trội tổng quát.
- Decision Tree kém Random Forest trên lần chia này; tổng hợp cây là một giải thích hợp lý, chưa phải bằng chứng nhân quả.
- Linear Regression có sai số lớn nhất; quan hệ tuyến tính có thể chưa đủ để biểu diễn dữ liệu.
- Kết quả chỉ phản ánh một lần chia dữ liệu seed=42. Không chọn hoặc chỉnh tham số dựa trên Test. Nếu cần chọn mô hình cho nghiên cứu tiếp, dùng Validation hoặc cross-validation rồi đánh giá trên tập giữ riêng.

## 10. Báo cáo `evaluation.html` và biểu đồ

| Biểu đồ | Cách diễn giải |
|---|---|
| MSE comparison | Cột thấp hơn tương ứng sai số bình phương nhỏ hơn |
| R² comparison | Cột cao hơn thể hiện mức giải thích biến thiên tốt hơn trên cùng Test |
| Actual vs Predicted | Điểm càng gần đường chéo y=x càng sát thực tế; trên đường là dự đoán cao, dưới đường là dự đoán thấp |
| Loss / MAE history | Theo dõi Train và Validation qua epoch |

![MSE](../../images/output/MSE_comparison.png)
![R2](../../images/output/R2_comparison.png)

![Linear Regression](../../images/output/linear_regression_scatter.png)
![Decision Tree](../../images/output/decision_tree_scatter.png)
![Random Forest](../../images/output/random_forest_scatter.png)
![MLP](../../images/output/mlp_scatter.png)

Kết quả số lưu tại `report/eval_result/metrics.csv`, từng dự đoán lưu tại `predictions.csv` trong cùng thư mục. Hình ảnh được sinh khi chạy pipeline; báo cáo không tự tạo số liệu mới.

## 11. Demo Web — Inference

File: `scripts/demo_web.py`. Streamlit tải scaler và model đã học; hiển thị bảng metrics. Form nhận 13 giá trị, mặc định lấy trung vị từng cột từ dữ liệu CSV. Khi bấm Predict, chương trình tạo một hàng đúng thứ tự đặc trưng, chuẩn hóa bằng scaler đã lưu và gọi predict của bốn mô hình. Không huấn luyện lại. Giá trị được hiển thị theo nghìn USD.

```powershell
python -m streamlit run Lab4/scripts/demo_web.py
```

Server đã khởi động thành công ở localhost:8501 theo log nhóm gửi. Cần xác nhận form Predict thực sự trả về đủ bốn kết quả; chưa có ảnh hoặc log xác nhận thao tác này.

## 12. Kiểm thử

```powershell
python -m pytest Lab4/tests -v
```

Kết quả trên máy nhóm: **8 passed in 2.01s**.

| Kiểm thử | Kết quả |
|---|---|
| test_split_and_scaling | Passed |
| test_perfect_prediction | Passed |
| test_known_errors | Passed |
| test_regressors — Linear Regression | Passed |
| test_regressors — Decision Tree | Passed |
| test_regressors — Random Forest | Passed |
| test_mlp | Passed |
| test_gradient | Passed |

Kiểm thử gradient giúp đối chiếu đạo hàm backpropagation với xấp xỉ số. Các test đã qua không đồng nghĩa chương trình đúng với mọi đầu vào.

## 13. Hướng dẫn tái lập kết quả

Tại thư mục gốc GROUP2_ML, trong môi trường Python đã kích hoạt:

```powershell
python -m pip install -r Lab4/requirements-lab4.txt
python -m Lab4.main
python -m pytest Lab4/tests -v
Start-Process Lab4/report/data.html
Start-Process Lab4/report/evaluation.html
python -m streamlit run Lab4/scripts/demo_web.py
```

Nếu chưa có dữ liệu, cần Internet để tải OpenML. Model và scaler được tái tạo từ pipeline, không cần đưa file mô hình lên Git. Khi báo cáo thay đổi, cập nhật bảng kết quả theo metrics.csv mới.

## 14. Kết luận và hướng phát triển

Lab4 đã thực hiện bài toán hồi quy giá nhà, triển khai bốn mô hình From Scratch và so sánh trên cùng Test. MLP học quan hệ phi tuyến thông qua hai lớp ẩn, MSE, Backpropagation và Adam. Random Forest có kết quả tốt nhất trong lần chạy được ghi nhận, MLP bám sát về MSE/R². Các test đều passed.

Hướng hoàn thiện: kiểm tra demo dự đoán; bổ sung kiểm thử đầu vào sai shape, NaN, dự đoán trước fit và khả năng lưu/tải mô hình; EDA chỉ dựa trên Train nếu dùng để quyết định thiết kế; cross-validation và đánh giá độ ổn định; thay dữ liệu có vấn đề đạo đức bằng bộ dữ liệu phù hợp hơn nếu được giảng viên cho phép.

**Ghi chú phạm vi:** Báo cáo dựa trên source ZIP đã cung cấp và log thực nghiệm của nhóm. Chưa kiểm tra trực tiếp toàn bộ repository cục bộ, hình ảnh báo cáo hoặc giao diện demo trên máy nhóm.
