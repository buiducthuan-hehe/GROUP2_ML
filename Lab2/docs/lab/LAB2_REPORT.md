# BÁO CÁO LAB 2 — DỰ BÁO DOANH SỐ SẢN PHẨM

**Môn học:** Machine Learning — Supervised Learning  
**Nhóm:** GROUP2_ML  
**Bài toán:** Predicting Product Sales (Regression / Time-series Forecasting)  
**Thư mục thực hiện:** `Lab2/`  
**Phạm vi thực nghiệm:** 6 cửa hàng × 6 nhóm sản phẩm; dự báo 14 ngày.

> **Phạm vi báo cáo:** Tài liệu mô tả phiên bản **Lab 2 tinh gọn** đang sử dụng (`training.py`, `evaluate.py`, `demo_web.py`). Không trộn kết quả của các thí nghiệm 1.782 chuỗi trước đây. Các con số đánh giá dưới đây được lấy từ kết quả đã chạy và hiển thị trong hội thoại; khi nộp chính thức, đối chiếu thêm với `report/eval_result/lab2_results.json` tại máy nhóm.

## MỤC LỤC

1. Giới thiệu bài toán  
2. Cấu trúc Lab 2 và trách nhiệm từng thư mục  
3. Luồng hoạt động từ dữ liệu đến dự đoán  
4. Nguồn và thành phần dữ liệu  
5. Tiền xử lý, chia tập và chống rò rỉ dữ liệu  
6. EDA và báo cáo `data.html`  
7. Biểu diễn dữ liệu bằng Feature Engineering  
8. Bốn thuật toán được so sánh  
9. Training, Pipeline và Time-Series Cross-Validation  
10. Kết quả Test và phân tích sai số  
11. Save Model, Inference và Demo  
12. Kết luận, giới hạn và hướng phát triển  

---

## 1. Giới thiệu bài toán

### 1.1. Bối cảnh

Doanh số của cửa hàng thay đổi theo ngày, nhóm sản phẩm, mức khuyến mãi và thói quen mua sắm. Nếu dự báo được mức bán trong tương lai, cửa hàng có thể tham khảo để chuẩn bị tồn kho và kế hoạch vận hành.

### 1.2. Bài toán và mục tiêu

Bài toán thuộc **Supervised Learning — Regression**: dùng các đặc trưng đã biết để dự đoán giá trị số `sales`. Vì dữ liệu có thứ tự thời gian, nhóm đánh giá bằng các cửa sổ thời gian thay vì chia ngẫu nhiên.

- **Input (X):** cửa hàng, nhóm hàng, ngày dự báo, khuyến mãi và thống kê doanh số trước ngày dự báo.
- **Target (y):** giá trị `sales` của từng ngày, từng cửa hàng và từng nhóm hàng.
- **Đầu ra ứng dụng:** dự báo 14 ngày, biểu đồ lịch sử–dự báo và bảng dự đoán CSV.
- **Mục tiêu học thuật:** so sánh bốn thuật toán tự viết, chọn mô hình trên Validation, sau đó đánh giá trên Test bằng các chỉ số hồi quy.

### 1.3. Sản phẩm của nhóm

Một bộ Lab khép kín có dữ liệu đã lọc, EDA, chức năng tạo đặc trưng thống nhất, mô hình dự báo được lưu, báo cáo đánh giá và Demo Streamlit. Sản phẩm được thiết kế cho mục đích thực hành, **không phải hệ thống kinh doanh thương mại**.

## 2. Cấu trúc Lab 2 và trách nhiệm từng thư mục

### 2.1. Cây thư mục chính

```text
GROUP2_ML_LAB2/
├── Lab1/                                 # Lab 1: phân loại email Spam/Ham
├── Lab2/
│   ├── data/
│   │   ├── raw_data/                     # Dữ liệu gốc, không chỉnh sửa
│   │   ├── data_annotation/
│   │   │   ├── train.csv                 # Train nguồn
│   │   │   └── test.csv                  # Test nội bộ có nhãn
│   │   ├── processed/
│   │   │   ├── train_small.csv
│   │   │   ├── test_small.csv
│   │   │   └── subset_info.json
│   │   ├── scripts/
│   │   │   ├── data_collection.py
│   │   │   ├── data_preprocessing.py
│   │   │   ├── feature_engineering.py
│   │   │   └── eda.py
│   │   └── README.md
│   ├── model/
│   │   ├── algorithms/
│   │   │   ├── linear_regression.py
│   │   │   ├── decision_tree.py
│   │   │   ├── random_forest.py
│   │   │   └── gradient_boosting.py
│   │   └── saved_models/
│   │       └── sales_model.joblib
│   ├── scripts/
│   │   ├── training.py
│   │   ├── evaluate.py
│   │   └── demo_web.py
│   ├── tests/                             # Kiểm thử thuật toán và pipeline
│   ├── docs/
│   │   ├── design/ARCHITECTURE.md
│   │   ├── lab/LAB2_QUY_TRINH.md
│   │   ├── lab/LAB2_REPORT.md            # Báo cáo này sau khi sao chép
│   │   └── ML_algorithms/                # Tài liệu 4 thuật toán
│   ├── report/
│   │   ├── data.html                     # 6 biểu đồ EDA tương tác
│   │   ├── evaluation.html               # 3 biểu đồ Test tương tác
│   │   ├── figures/
│   │   │   ├── 01_daily_sales.png
│   │   │   └── 02_family_sales.png
│   │   └── eval_result/
│   │       ├── lab2_results.json
│   │       └── test_predictions.csv
│   ├── config.py                         # Một nơi định nghĩa cấu hình
│   ├── paths.py                          # Một nơi định nghĩa đường dẫn
│   └── README.md
├── .gitignore
└── README.md
```

*Đã lược bỏ `__init__.py`, bộ nhớ đệm và các dữ liệu gốc lớn cho dễ đọc. Các file đầu ra `.html`, `.joblib`, CSV đánh giá được tạo khi chạy đúng bước.*

### 2.2. Trách nhiệm của các file quan trọng

| File | Nhiệm vụ chính | Đầu ra |
|---|---|---|
| `data_preprocessing.py` | Lọc tập con cố định, kiểm tra chuỗi đủ ngày | `train_small.csv`, `test_small.csv`, `subset_info.json` |
| `eda.py` | Phân tích mô tả từ Train | `data.html`, 2 PNG |
| `feature_engineering.py` | Tạo X từ thông tin trước kỳ dự báo; hỗ trợ Baseline, Metrics | Ma trận đặc trưng |
| `training.py` | 3 Fold thời gian, so sánh bốn thuật toán, fit mô hình được chọn | `.joblib`, kết quả CV trong JSON |
| `evaluate.py` | Tải mô hình và đánh giá trên Test nội bộ | JSON, CSV, `evaluation.html` |
| `demo_web.py` | Nhập thông tin và hiển thị dự báo bằng model đã lưu | Giao diện Streamlit |
| `config.py` | Giữ chung số cửa hàng, nhóm hàng, khoảng ngày, Fold, đặc trưng | Cấu hình duy nhất |
| `paths.py` | Chuẩn hóa đường dẫn đọc/ghi | Tránh hardcode đường dẫn khắp project |

### 2.3. Nguyên tắc tổ chức giống Lab 1

**Tách rõ Data → Feature Engineering → Training → Evaluation → Demo.** Không đặt thuật toán vào UI, không viết nhiều bản Training hoạt động song song; mỗi phần có nhiệm vụ riêng và dùng chung logic tạo đặc trưng.

## 3. Luồng hoạt động từ dữ liệu đến dự đoán

```text
TRAIN/TEST NGUỒN
   │
   ▼
Data Preprocessing (lọc 6 store × 6 family)
   ├── train_small.csv ──► EDA ──► data.html
   └── test_small.csv
              │
Train nhỏ ────┴──► Feature Engineering (cùng một build_features)
              │
              ▼
      Training: 3-fold thời gian
              │
              ▼
   So sánh 4 thuật toán bằng Mean CV RMSE
              │
              ▼
       Fit lại mô hình được chọn
              │
              ▼
         sales_model.joblib
              ├──► Evaluation: Test + Baseline + evaluation.html
              └──► Demo Web: dự báo 14 ngày
```

**Training Phase:** dùng các cặp X–y có nhãn để điều chỉnh mô hình. **Inference Phase:** chỉ tạo X và gọi `predict()`, không cần biết trước y. **Evaluation Phase:** lấy y Test sau khi dự đoán để tính sai số, không đưa y Test vào Feature Engineering.

## 4. Nguồn và thành phần dữ liệu

### 4.1. Nguồn

Nhóm sử dụng bộ dữ liệu bán hàng **Store Sales — Time Series Forecasting**, gồm thông tin ngày, cửa hàng, nhóm sản phẩm, khuyến mãi và doanh số. Tập nguồn có nhiều file phụ (cửa hàng, sự kiện, giá dầu...), nhưng bản Lab 2 tinh gọn **chỉ huấn luyện với các cột được mô tả dưới đây**. Không nói mô hình hiện tại có dùng Holiday hoặc Oil nếu code không sử dụng.

### 4.2. Các cột sử dụng

| Cột | Ý nghĩa | Vai trò |
|---|---|---|
| `date` | Ngày ghi nhận bán hàng | Xác định thời gian và chuỗi lịch sử |
| `store_nbr` | Mã cửa hàng | Đặc trưng danh mục |
| `family` | Nhóm sản phẩm | Đặc trưng danh mục |
| `onpromotion` | Số mặt hàng đang khuyến mãi | Đặc trưng số |
| `sales` | Doanh số thực tế | Nhãn y hoặc lịch sử đã biết, không dùng sales của chính ngày cần dự báo làm X |

### 4.3. Tập con phục vụ Lab

- **Cửa hàng:** 1, 2, 3, 4, 5, 6.
- **Nhóm hàng:** `GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`, `BREAD/BAKERY`.
- **Số chuỗi:** 6 × 6 = **36 chuỗi**.
- **Train nguồn đã lọc:** 01/03–31/07/2017, **5.508 dòng** (153 ngày × 36 chuỗi).
- **Test đã lọc:** 01–14/08/2017, **504 dòng** (14 ngày × 36 chuỗi).

**Phân biệt quan trọng:** 5.508 dòng là **toàn bộ tập Train đã chuẩn bị**, không có nghĩa cả 5.508 dòng đều là nhãn được dùng ở bước fit Final. `training.py` tạo dữ liệu huấn luyện bằng **6 cửa sổ mục tiêu × 14 ngày × 36 chuỗi = 3.024 mẫu mục tiêu**, đồng thời dùng dữ liệu trước từng cửa sổ để tạo đặc trưng lịch sử.

### 4.4. Vì sao chọn tập con?

Bài Lab tập trung vào nguyên lý và quy trình Machine Learning, không yêu cầu triển khai cho toàn bộ chuỗi bán hàng. Tập con cố định giúp thời gian thực thi phù hợp, biểu đồ dễ đọc, kiểm thử được và dễ trình bày. **Giảm dữ liệu không tự động làm tăng độ chính xác**; chất lượng vẫn phải đánh giá bằng Validation và Test.

## 5. Tiền xử lý, chia tập và chống rò rỉ dữ liệu

### 5.1. Lọc và kiểm tra dữ liệu

`data_preprocessing.py` đọc Train/Test nguồn theo từng phần, lọc danh sách cửa hàng, nhóm hàng và thời gian trong `config.py`; kiểm tra dữ liệu thiếu, trùng cặp `(date, store_nbr, family)`, doanh số âm và kiểm tra **mỗi chuỗi có đủ ngày** trước khi ghi CSV. File nguồn không bị ghi đè.

### 5.2. Phân chia dữ liệu theo thời gian

- Train: từ 01/03 đến 31/07/2017.
- Test: 01–14/08/2017.
- Validation: 3 Fold bắt đầu ngày 20/06, 04/07 và 18/07/2017, mỗi Fold dự báo 14 ngày.

Không chia ngẫu nhiên vì điều đó không mô phỏng đúng hoạt động “dùng quá khứ dự báo tương lai”.

### 5.3. Các cửa sổ huấn luyện

Tại mỗi Fold, chương trình dùng **6 cửa sổ mục tiêu 14 ngày nằm hoàn toàn trước Validation**. Mỗi cửa sổ mục tiêu được gắn với lịch sử 14 ngày **trước chính cửa sổ đó**. Điều này giúp tạo các ví dụ đào tạo có hình thức giống khi dự báo tương lai.

Ở bước fit Final cho kỳ 01–14/08, các cửa sổ mục tiêu nằm trước 01/08. Dữ liệu trước từng cửa sổ chỉ dùng để tính các đặc trưng lịch sử; Test không được dùng để fit.

### 5.4. Phòng tránh Data Leakage

1. Không lấy `sales` của ngày cần dự đoán làm đặc trưng đầu vào.
2. Lịch sử dùng để tạo X phải có ngày **nhỏ hơn** ngày bắt đầu cửa sổ dự báo.
3. Không lấy doanh số nằm trong Validation/Test để tạo đặc trưng cho chính kỳ dự báo đó.
4. `StandardScaler` và `OneHotEncoder` nằm trong Pipeline, chỉ fit trên Train mỗi Fold.
5. Chọn mô hình theo Validation, không theo Test.

**Ví dụ:** dự báo 01–14/08 thì `mean_7` lấy 25–31/07, `mean_14` lấy 18–31/07. Không lấy doanh số 01/08 trở đi để tính đặc trưng.

## 6. EDA và báo cáo `data.html`

### 6.1. Mục đích

EDA là bước **phân tích khám phá dữ liệu**, giúp tìm đặc điểm doanh số trước khi huấn luyện. `data.html` sử dụng **Train**, không sử dụng nhãn Test. Có thể rê chuột xem giá trị, phóng to biểu đồ và dùng khi thuyết trình.

### 6.2. Sáu góc nhìn trong báo cáo

| Biểu đồ | Câu hỏi được trả lời | Cách diễn giải |
|---|---|---|
| 01. Tổng doanh số theo ngày | Doanh số thay đổi ra sao? | Nhìn xu hướng, đỉnh/đáy, dao động theo thời gian |
| 02. Theo nhóm hàng | Nhóm nào có tổng sales cao? | So sánh quy mô nhóm hàng |
| 03. Theo cửa hàng | Cửa hàng nào bán nhiều hơn? | So sánh tổng sales giữa các store |
| 04. Theo thứ trong tuần | Có khác biệt T2–CN không? | Tìm dấu hiệu chu kỳ tuần |
| 05. Phân phối `sales` | Doanh số tập trung ở khoảng nào? | Xem lệch phân phối và các giá trị lớn |
| 06. Khuyến mãi và doanh số | Mức khuyến mãi khác nhau có doanh số thế nào? | Thống kê liên hệ quan sát, không khẳng định nhân quả |

### 6.3. Các nhận xét từ kết quả đã hiển thị

Trong tập con, doanh số có dao động theo ngày; **GROCERY I** là nhóm có tổng doanh số cao nhất, **Store 03** là cửa hàng có tổng doanh số cao nhất theo biểu đồ đã xem; phân phối doanh số có đuôi phải. Các nhận xét này **chỉ thuộc tập con 36 chuỗi** và không nhất thiết đại diện toàn bộ cửa hàng hoặc các năm khác.

### 6.4. Phân biệt EDA với Evaluation

`data.html` mô tả **đầu vào và dữ liệu Train**. `evaluation.html` đánh giá **kết quả dự đoán và nhãn Test**. Hai báo cáo có vai trò khác nhau và không thay thế nhau.

## 7. Biểu diễn dữ liệu bằng Feature Engineering

### 7.1. Vì sao phải tạo đặc trưng?

Thuật toán hồi quy không tự hiểu ngày tháng hay ý nghĩa kinh doanh của từng dòng CSV. `build_features()` chuyển dữ liệu thành bảng X có cấu trúc, giúp mô hình nhìn thấy ngữ cảnh theo cửa hàng–nhóm sản phẩm và lịch sử trước kỳ dự báo.

### 7.2. Danh sách 10 đặc trưng của phiên bản hiện tại

**8 đặc trưng số:**

| Đặc trưng | Ý nghĩa |
|---|---|
| `onpromotion` | Số mặt hàng khuyến mãi được biết/giả định cho ngày cần dự báo |
| `day_of_week` | Thứ trong tuần, mã hóa từ 0 đến 6 |
| `is_weekend` | Cờ ngày cuối tuần |
| `mean_7` | Sales trung bình 7 ngày trước lúc bắt đầu dự báo, theo từng cặp store–family |
| `mean_14` | Sales trung bình 14 ngày trước lúc bắt đầu dự báo |
| `same_weekday_mean` | Sales trung bình của **cùng thứ** trong hai tuần lịch sử |
| `same_weekday_latest` | Sales của **cùng thứ gần nhất** trong lịch sử |
| `trend_7` | `2 × (mean_7 − mean_14)` — chỉ báo chênh lệch mức bán gần đây |

**2 đặc trưng danh mục:** `store_nbr`, `family`.

`day_of_week` và `is_weekend` thay đổi theo ngày dự báo; `same_weekday_*` cũng thay đổi theo thứ, nên dự đoán **có khả năng** thay đổi giữa các ngày. Tuy nhiên, Random Forest vẫn có thể trả giá trị giống nhau cho một số ngày; không được chỉnh số cho biểu đồ đẹp.

### 7.3. Tiền xử lý trước thuật toán

`make_preprocessor()` tạo `ColumnTransformer` với:

- `StandardScaler`: chuẩn hóa các đặc trưng số.
- `OneHotEncoder(handle_unknown="ignore")`: chuyển mã cửa hàng và nhóm hàng thành biểu diễn số.

Bộ xử lý được fit **bên trong Pipeline** cùng mô hình, nhờ vậy Validation/Test không được dùng để học tham số chuẩn hóa hoặc danh mục từ tương lai.

### 7.4. Ví dụ tạo X và y

Giả sử mục tiêu là dự báo `BEVERAGES` của Store 03 vào ngày 05/08/2017. `X` chứa Store 03, `BEVERAGES`, thứ của ngày 05/08, số khuyến mãi dự kiến và các thống kê lịch sử đến **31/07**. `y` là doanh số thực tế ngày 05/08 nhưng **chỉ được dùng khi chấm điểm**, không đưa vào X.

## 8. Bốn thuật toán được so sánh

| Thuật toán | Nguyên lý chính | Cấu hình trong bản Lab gọn |
|---|---|---|
| **Linear Regression** | Học công thức tuyến tính giữa X và y | `epochs=100`, `learning_rate=0.1`, `batch_size=128` |
| **Decision Tree** | Tách dữ liệu thành các nhánh điều kiện, dự đoán theo nút lá | `max_depth=6`, `min_samples_split=10`, `min_samples_leaf=5` |
| **Random Forest** | Kết hợp dự đoán từ nhiều cây quyết định để giảm phụ thuộc một cây | `n_estimators=5`, `max_depth=6`, `min_samples_split=10`, `min_samples_leaf=5` |
| **Gradient Boosting** | Tạo các cây theo trình tự, cây sau hỗ trợ sửa sai cây trước | `n_estimators=8`, `max_depth=3`, `learning_rate=0.1` |

**Lưu ý:** Đây là các thuật toán nhóm **tự triển khai** trong `model/algorithms/`. Scikit-learn chủ yếu hỗ trợ Pipeline, mã hóa, chuẩn hóa và một số phép đo, không được nhầm với việc nhóm gọi bốn bộ ước lượng hồi quy dựng sẵn của sklearn.

### 8.1. Hyperparameter là gì?

Hyperparameter là cấu hình đặt **trước** khi fit. Ví dụ, `max_depth` giới hạn độ sâu cây; `n_estimators` là số cây; `learning_rate` điều chỉnh bước học. Nó khác với các ngưỡng chia cây hoặc trọng số mà thuật toán học từ Train.

### 8.2. Vì sao cần so sánh nhiều thuật toán?

Mỗi mô hình có giả định và khả năng biểu diễn khác nhau. Không thể nói Random Forest luôn tốt nhất mọi bài; nhóm so sánh trên **cùng Fold** và dựa vào số liệu RMSE để chọn trong phạm vi cấu hình đã thử.

## 9. Training, Pipeline và Time-Series Cross-Validation

### 9.1. Training Phase

`training.py` đọc **`train_small.csv`**, không đọc `test_small.csv` khi chọn mô hình. Với mỗi thuật toán, chương trình tạo Pipeline gồm `preprocessor` rồi `regressor`, fit trên dữ liệu Train cửa sổ và dự đoán trên Validation.

### 9.2. Ba Fold theo thời gian

| Fold | Bắt đầu Validation | Kết thúc Validation | Quy tắc |
|---|---|---|---|
| 1 | 20/06/2017 | 03/07/2017 | Chỉ học các cửa sổ trước 20/06 |
| 2 | 04/07/2017 | 17/07/2017 | Chỉ học các cửa sổ trước 04/07 |
| 3 | 18/07/2017 | 31/07/2017 | Chỉ học các cửa sổ trước 18/07 |

Mỗi lần đánh giá có **504 dòng Validation** (36 chuỗi × 14 ngày). Các giá trị đặc trưng của mỗi kỳ đều dựa trên lịch sử trước ngày bắt đầu kỳ đó.

### 9.3. So sánh kết quả CV đã ghi nhận

| Thuật toán | Mean CV RMSE |
|---|---:|
| Linear Regression | 385,49 |
| Decision Tree | 456,46 |
| **Random Forest** | **375,34** |
| Gradient Boosting | 1.059,25 |

**Random Forest được chọn**, vì có Mean CV RMSE thấp nhất trong bốn cấu hình thử. RMSE thấp nghĩa là sai số bình phương trung bình sau khi lấy căn thấp hơn; **không phải accuracy phần trăm**.

### 9.4. Fit Final và khả năng tái lập

Sau khi chốt thuật toán từ ba Fold, chương trình tạo lại dữ liệu cửa sổ trước **01/08/2017** và fit Pipeline cuối. Trong cấu hình này số mẫu mục tiêu là **3.024** (6 × 14 × 36), dùng thêm lịch sử từ Train để tính X.

`config.py` tập trung `SEED=42`, 6 store, 6 family, các ngày, số Fold, danh sách đặc trưng và `TRAIN_WINDOWS=6`. Model cuối được lưu bằng `joblib`; báo cáo lựa chọn mô hình nằm trong `lab2_results.json`.

### 9.5. Vì sao không chọn mô hình theo Test?

Test cần để ước lượng hiệu quả sau quá trình lựa chọn. Nếu xem điểm Test rồi liên tục thay cấu hình, điểm số cuối có thể bị thiên lệch. Trong bản Lab này, chọn thuật toán theo Validation; tuy nhiên nhóm **đã từng xem Test nội bộ trong quá trình thử nghiệm trước**, nên phải gọi kết quả cuối là *đánh giá hồi cứu*, không mô tả là kiểm định hoàn toàn mới.

## 10. Kết quả Test và phân tích sai số

### 10.1. Cách đánh giá

`evaluate.py` tải mô hình đã lưu, tạo X cho 01–14/08 dựa trên lịch sử Train trước 01/08, dự đoán, rồi so với nhãn `sales` của **504 bản ghi Test**. Giá trị dự báo âm (nếu có) được giới hạn về 0 khi xuất dự đoán. Nhãn Test **không đi vào** `build_features()` để tính X.

### 10.2. Các chỉ số hồi quy

| Chỉ số | Random Forest | Baseline 7 ngày |
|---|---:|---:|
| MSE | 251.814,93 | 339.854,27 |
| RMSE | 501,81 | 582,97 |
| R² | 0,9415 | 0,9210 |
| MAPE | 19,62% | 21,55% |
| MAE | 307,22 | 379,07 |

### 10.3. Đối chiếu Baseline 7 ngày

Baseline lấy doanh số **trung bình 7 ngày trước 01/08** của từng cặp store–family, rồi dùng làm dự báo cho kỳ Test.

| Phương pháp | Test RMSE |
|---|---:|
| **Random Forest** | **≈ 501,82** |
| Baseline 7 ngày | ≈ 582,97 |

Tỷ lệ giảm RMSE trên Test nội bộ: `(582,97 − 501,82) / 582,97 × 100 ≈ 13,9%`. Tín hiệu này cho thấy mô hình có lợi hơn Baseline ở giai đoạn được kiểm tra, **không đảm bảo tương lai luôn tốt hơn**.

### 10.4. Ba biểu đồ trong `evaluation.html`

1. **Actual vs Predicted theo ngày:** cộng doanh số của 36 chuỗi mỗi ngày; quan sát đường tổng thực tế, ML và Baseline.
2. **So sánh RMSE:** hiển thị số đo trên **504 bản ghi**; cột thấp hơn là sai số tốt hơn.
3. **Phân phối residual:** `residual = actual − predicted`; dương nghĩa là dự đoán thấp hơn thực tế, âm là dự đoán cao hơn.

**Cẩn thận khi diễn giải:** hai đường tổng sales nhìn gần nhau có thể che giấu sai số lớn ở từng nhóm hàng. Vì vậy phải giữ `test_predictions.csv`, nơi có các cột `date`, `store_nbr`, `family`, `actual_sales`, `predicted_sales`, `baseline_7d`.

### 10.5. Hạn chế

Kết quả chỉ áp dụng cho sáu cửa hàng và sáu nhóm hàng đã lọc; giai đoạn Test chỉ dài 14 ngày. Tập Test nội bộ từng được tham khảo trong quá trình phát triển trước đây. Ngoài ra, giả định khuyến mãi trong Demo phải hợp lý so với dữ liệu Train; không thể hiểu việc tăng khuyến mãi là nguyên nhân chắc chắn làm sales tăng.

## 11. Save Model, Inference và Demo

### 11.1. Save Model

Pipeline đã fit được lưu tại `Lab2/model/saved_models/sales_model.joblib`. File chứa bộ tiền xử lý đã học và Random Forest tự viết, cho phép dự báo lại mà không phải chạy Training mỗi lần mở giao diện.

### 11.2. Inference Phase

```text
Chọn Store + Family + khuyến mãi
       │
       ▼
Tạo 14 ngày mục tiêu: 01–14/08/2017
       │
       ▼
Đọc lịch sử Train trước 01/08
       │
       ▼
build_features() → 10 đặc trưng chung
       │
       ▼
Pipeline đã lưu: Preprocessor + Random Forest
       │
       ▼
Dự đoán 14 giá trị sales → biểu đồ + bảng + CSV
```

### 11.3. Demo Streamlit

Lệnh mở: `python -m streamlit run Lab2/scripts/demo_web.py`.

Giao diện có lựa chọn cửa hàng, nhóm sản phẩm, số mặt hàng khuyến mãi giả định và nút dự báo 14 ngày. Tab dự báo minh họa nối lịch sử–tương lai. Tab kiểm chứng Test đối chiếu với doanh số thực tế **chỉ để đánh giá**, không để xây dựng X dự báo.

### 11.4. Vì sao thay khuyến mãi nhưng kết quả có thể giống nhau?

Random Forest gồm nhiều cây quyết định. Một số mức `onpromotion` có thể nằm ở cùng nhánh chia và cho cùng dự đoán. Mức khuyến mãi cao hơn cũng **không đồng nghĩa** sales dự đoán phải cao hơn: mô hình học tương quan từ Train, không đo lường tác động nhân quả của khuyến mãi.

### 11.5. Khác nhau giữa Training và Inference

| Training | Inference |
|---|---|
| Có nhãn y để học | Không cần biết y tương lai |
| Fit preprocessor và estimator | Chỉ dùng `transform` + `predict` từ pipeline đã lưu |
| So sánh các thuật toán bằng CV | Sử dụng duy nhất mô hình được chọn |
| Tạo ra `.joblib` | Tải `.joblib` và tạo kết quả |

## 12. Kết luận, giới hạn và hướng phát triển

Nhóm đã xây dựng một quy trình Lab 2 hoàn chỉnh, có cấu trúc thống nhất với Lab 1: dữ liệu → đặc trưng → bốn thuật toán → chọn mô hình trên Validation → đánh giá Test → Demo. Trong các cấu hình đã thử, Random Forest có Mean CV RMSE thấp nhất (≈375,34) và Test RMSE thấp hơn Baseline 7 ngày trên tập con nội bộ (≈501,82 so với ≈582,97).

**Giới hạn chính:** phạm vi 36 chuỗi, khoảng Test ngắn, nhãn Test từng được xem ở giai đoạn thử nghiệm, biến khuyến mãi mang tính quan sát chứ không đo nhân quả. Hướng phát triển tương lai có thể mở rộng cửa hàng/nhóm hàng, thử thêm các khoảng thời gian chưa từng xem và đánh giá riêng theo chuỗi, nhưng **không cần thực hiện thêm để hoàn thành Lab này**.


