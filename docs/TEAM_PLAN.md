# Phân công nhóm GROUP2_ML


| Ký hiệu | Họ tên | MSSV | Vai trò chính |
|---|---|---|---|
| A | | | Trưởng nhóm, tích hợp, báo cáo |
| B | | | Project 1: dữ liệu và tiền xử lý |
| C | | | Project 1: mô hình và đánh giá |
| D | | | Project 2: dữ liệu và feature engineering |
| E | | | Project 2: mô hình và đánh giá |

## A: Trưởng nhóm, tích hợp, báo cáo
- [ ] Mời cả nhóm vào repo (Settings → Collaborators), bật bảo vệ nhánh `main`
- [ ] Chốt bộ dữ liệu cuối cùng của hai project cùng B và D
- [ ] Review Pull Request, merge vào `main`
- [ ] Viết `project1_spam/predict.py` và `project2_sales/predict.py`, thử với dữ liệu mới
- [ ] Giữ `pytest` luôn chạy qua, cập nhật `README.md` (bảng kết quả, tên thành viên)
- [ ] Tổng hợp báo cáo cuối từ `report/report_template.md`, viết phần so sánh hai project
- [ ] Làm slide, tổ chức buổi tập nói

## B: Project 1, dữ liệu và tiền xử lý
- [ ] Tải dữ liệu spam (`python -m project1_spam.prepare_dataset`), điền nguồn vào `data/README.md`
- [ ] `project1_spam/data.py`: nạp dữ liệu, ánh xạ nhãn, bỏ trùng, chia train/test (stratify)
- [ ] `project1_spam/preprocess.py`: làm sạch văn bản, TF-IDF
- [ ] `project1_spam/notebooks/01_eda_B.ipynb`: phân bố nhãn, độ dài, đặc trưng ký tự, email mẫu, ghi nhận xét
- [ ] Báo cáo Project 1: mô tả bài toán, dữ liệu, tiền xử lý

## C: Project 1, mô hình và đánh giá
- [ ] `project1_spam/train.py` (chung `spam_experiment.py`): MultinomialNB, ComplementNB, Logistic Regression, LinearSVC trong Pipeline
- [ ] `project1_spam/evaluate.py`, `notebooks/02_modeling_final.ipynb`: bảng so sánh, confusion matrix, classification report
- [ ] Tinh chỉnh bằng GridSearchCV 5-fold trên Train (mặc định), so sánh trước và sau
- [ ] Báo cáo Project 1: mô hình, kết quả
- [ ] Hỗ trợ E khi tinh chỉnh Project 2

## D: Project 2, dữ liệu và feature engineering
- [ ] Chọn dữ liệu doanh số, liệt kê đặc trưng thật sự có vào `data/README.md`
- [ ] `project2_sales/data.py`: làm sạch, xử lý thiếu và outlier (ghi lý do), chia theo thời gian nếu có ngày
- [ ] `project2_sales/features.py`: đặc trưng từ ngày, độ phổ biến, marketing, one-hot, scaler
- [ ] `project2_sales/notebooks/01_eda.ipynb`
- [ ] Phân tích email bị FP/FN của Project 1 sau khi C xong mô hình
- [ ] Báo cáo Project 2: dữ liệu, làm sạch, feature engineering

## E: Project 2, mô hình và đánh giá
- [ ] `project2_sales/train.py`: Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting
- [ ] `project2_sales/evaluate.py`, `notebooks/02_modeling_final.ipynb`: RMSE/MAE/R², dự đoán so với thực tế, phần dư, so train với test
- [ ] Tinh chỉnh mô hình tốt nhất, feature importance, nhận xét về kinh doanh
- [ ] Phần mở rộng Project 1: từ đẩy về spam nhất, thử Random Forest
- [ ] Báo cáo Project 2: mô hình, kết quả

## Quy ước Git
- Mỗi người làm trên nhánh riêng: `feature/p1-eda`, `feature/p1-model`, `feature/p2-features`, `feature/p2-model`, `feature/report`
- Trước khi làm: `git pull origin main`. Làm xong: push nhánh, mở Pull Request, nhờ A review
- Notebook: **Clear All Outputs** trước khi commit; mỗi notebook chỉ một người sửa
- Không đẩy dữ liệu và mô hình lớn lên git (đã có `.gitignore`)

## Lịch (khoảng 2 tuần)
| Giai đoạn | Việc | Ai |
|---|---|---|
| Ngày 1 đến 2 | Mời thành viên, chốt dữ liệu, mỗi người clone repo | Cả nhóm, A điều phối |
| Ngày 2 đến 4 | EDA và tiền xử lý hai project | B, D |
| Ngày 4 đến 7 | Huấn luyện, so sánh mô hình; `predict.py`, test | C, E, A |
| Ngày 8 đến 10 | Tinh chỉnh, phân tích lỗi, feature importance, mở rộng | C, D, E |
| Ngày 10 đến 12 | Viết phần báo cáo của mình | B, C, D, E |
| Ngày 12 đến 14 | Gộp báo cáo, slide, chạy lại notebook từ đầu, tập nói | A và cả nhóm |
