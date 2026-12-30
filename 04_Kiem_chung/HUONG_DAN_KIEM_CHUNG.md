# Hướng dẫn kiểm chứng kết quả

Tài liệu này giúp giảng viên tự kiểm tra rằng mọi con số trong báo cáo và slide đều sinh ra từ dữ liệu và mã nguồn đi kèm, không chỉnh tay.

## 1. Kiểm tra dữ liệu gốc

Tệp `03_Ma_nguon/data-leakage-evaluation-reliability/data/fraud_detection.csv` có mã băm SHA-256:

```
9a009cd6d20720b2faed8a8b4d5eb45d99008d6bc4fc77dd9b5a104166c62b9d
```

Lệnh kiểm tra:

```
# Windows (PowerShell)
Get-FileHash data\fraud_detection.csv -Algorithm SHA256
# Linux / macOS
sha256sum data/fraud_detection.csv
```

Mã nguồn tự kiểm tra mã băm này mỗi khi nạp dữ liệu và dừng ngay nếu dữ liệu bị sửa.

## 2. Chạy lại toàn bộ thực nghiệm

```
cd 03_Ma_nguon/data-leakage-evaluation-reliability
pip install -r requirements.txt
python -m pytest -v tests        # 4 bài kiểm tra chống rò rỉ
python run_experiments.py        # 585 lần huấn luyện, khoảng 10 phút
python plot_results.py           # 16 hình
```

Kết quả mới được ghi vào `results/`. So sánh với các tệp cùng tên trong thư mục `results/` đã nộp: với cùng phiên bản thư viện (scikit-learn 1.9.1, imbalanced-learn 0.14.2), các con số trùng khớp.

## 3. Các bằng chứng có sẵn trong thư mục này

| Tệp | Nội dung |
|---|---|
| `nhat_ky_kiem_thu.txt` | Kết quả chạy 4 bài kiểm tra: H và T/V không chung người dùng hay giao dịch; tiền xử lý chuẩn chỉ học từ T |
| `nhat_ky_chay_lai.txt` | Nhật ký một lần chạy lại toàn bộ từ đầu (585 lần huấn luyện), kèm thời gian từng kịch bản |
| `doi_chieu_hai_lan_chay.csv` | So sánh lần chạy trong bài nộp với lần chạy lại độc lập: chênh lệch tối đa từng kịch bản |
| `doi_chieu_notebook_goc.csv` | So sánh mã nguồn mô-đun mới với kết quả của các notebook gốc trong kho mã ban đầu |
| `tai_lieu_tham_khao.md` | 27 tài liệu tham khảo, mỗi tài liệu có DOI hoặc đường dẫn gốc |
| `notebooks_goc/` | Các notebook gốc (01–05) và `leakage_utils.py`, để đối chiếu với mã mô-đun |

## 4. Truy vết một con số trong báo cáo

Ví dụ “P3 SMOTE 1:1, Random Forest, Δ_contam AP = +0,924” (Chương 4, slide 13):

1. Mở `results/preprocessing/preprocessing_summary.csv`.
2. Lọc `scenario = P3`, `level = 1:1`, `model = random_forest`, `metric = AP`.
3. Cột `delta_contam_mean` cho giá trị 0,9239.
4. Từng lần chạy (5 hạt giống) nằm trong `preprocessing_paired_deltas.csv`; từng lần huấn luyện nằm trong `preprocessing_results_raw.csv`.

Các bảng trong báo cáo được sinh tự động từ những tệp này bằng `01_Bao_cao/LaTeX/make_tables.py`.

## 5. Kết quả đối chiếu với notebook gốc

- Nhóm Feature (F2, F3, F4) và Duplicate (D1, U1, D3): trùng khớp hoàn toàn với notebook gốc (sai khác chỉ ở chữ số thứ 7 do làm tròn).
- Nhóm Preprocessing: P1, P2, P6 trùng khớp; riêng P3 (SMOTENC) lệch dưới 0,008 AP. Trên cùng một máy, chạy lại nhiều lần cho kết quả giống hệt; phần lệch nhiều khả năng đến từ khác biệt hệ điều hành và thư viện số học khi tìm láng giềng gần nhất. Kết luận không thay đổi.
