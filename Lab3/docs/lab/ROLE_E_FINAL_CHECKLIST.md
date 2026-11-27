# LAB 3 – ROLE E / FINAL CHECKLIST

## Đã xác nhận

- [x] Branch `feat/lab3-evaluation-integration` đã được tạo trên máy.
- [x] Module đánh giá E và tích hợp đã được cài vào workspace.
- [x] 17 bài test độc lập của E PASSED (26/11/2026).
- [x] `customers_clean.csv` được tái tạo từ 200 bản ghi A.
- [x] Có bản báo cáo nền với số liệu EDA A đã xác nhận.

## Đang thiếu / cần xác minh

- [ ] B bàn giao `customers_scaled.csv` (đúng ma trận B và C đã dùng).
- [ ] B bàn giao nhãn thật `kmeans_labels.csv` (cùng 200 customer_id).
- [ ] C bàn giao `dbscan_labels.csv` và `hierarchical_labels.csv`.
- [ ] Xác nhận `eps`, `min_samples`, `linkage`, K và phương pháp scaling.
- [ ] D bàn giao code/ảnh gốc–ảnh phân đoạn, thông số K và kích thước ảnh.
- [ ] Chạy `python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all` thành công.
- [ ] Kiểm tra `model_comparison.csv`, profile, scatter, `demo.html`.
- [ ] Cập nhật số liệu và kết luận vào `Lab3/docs/lab/LAB3_REPORT.md`.
- [ ] Chạy `python -m pytest Lab3/tests -v`; xử lý test lỗi nếu có.
- [ ] Commit có chọn lọc phần E; push branch; tạo PR; merge sau review.

## Lệnh kiểm tra có thể chạy ngay

```powershell
python -m Lab3.scripts.check_role_e
python -m pytest Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py Lab3/tests/test_role_e_handoff.py -v
```

## Lệnh kiểm tra chỉ đọc code từ remote branch (không checkout/merge)

```powershell
git fetch origin --prune
$branches = @('origin/hoa-lab3','origin/feature/lab3-dbscan-hierarchical','origin/feature/image-segmentation-d')
foreach ($branch in $branches) {
  Write-Host "`n===== $branch ====="
  git --no-pager diff --name-status origin/main $branch -- Lab3
}
```

Khi tìm được branch B/C/D: ưu tiên tạo/merge PR của chủ file vào `main` rồi mới đồng bộ branch E. Không giả mạo nhãn cụm hoặc tự ý ghi đè code của các thành viên.

## Git: stage có chọn lọc

```powershell
git branch --show-current
git status --short
git add Lab3/main.py Lab3/scripts/evaluate.py Lab3/scripts/demo_web.py
git add Lab3/scripts/check_role_e.py Lab3/scripts/cluster_handoff.py Lab3/scripts/final_report.py
git add Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py Lab3/tests/test_role_e_handoff.py
git add Lab3/docs/lab/LAB3_REPORT.md Lab3/docs/lab/ROLE_E_FINAL_CHECKLIST.md
git diff --cached --check
git --no-pager diff --cached --stat
```

Không `git add .` vì repo có thể có `demo_presentation/` chưa theo dõi.
