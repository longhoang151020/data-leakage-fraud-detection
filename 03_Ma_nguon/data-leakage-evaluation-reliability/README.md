# Ảnh hưởng của Data Leakage đến độ chính xác và khả năng tổng quát hóa của mô hình Machine Learning

Nghiên cứu thực nghiệm trên bài toán **phát hiện giao dịch gian lận** (`data/fraud_detection.csv`).
Mục tiêu: đo xem mỗi kiểu rò rỉ dữ liệu (data leakage) làm **điểm đánh giá bị thổi phồng** bao nhiêu,
và điểm đó lệch bao xa so với **hiệu năng thật** trên một tập kiểm tra sạch.

> **Lưu ý:** các tài liệu cũ trong thư mục `MarkDown/` (handoff, protocol v1, bộ dữ liệu ULB) đã lỗi thời.
> README này và mã trong `src/` là phiên bản đúng. Số liệu theo kết quả chạy lại (khớp các notebook gốc).

## 1. Thiết kế thực nghiệm

| Thành phần | Mô tả |
|---|---|
| Dữ liệu | 51.000 giao dịch, 4.000 người dùng, tỷ lệ gian lận 4,92%, 1.000 mã giao dịch lặp (881 bản sao giống hệt, 119 gần trùng) |
| `CLEAN_HOLDOUT` (H) | 20% dữ liệu, chia theo `User_ID` (StratifiedGroupKFold, seed 2026). Không kịch bản nào được chạm vào H |
| `CONTROL_VALID` | Nhánh đối chứng: pipeline đúng chuẩn, mọi bước fit chỉ trên tập huấn luyện T |
| `CONTAMINATED_EVAL` | Nhánh bị nhiễm: vi phạm **đúng một** quy tắc, mọi thứ khác giữ nguyên |
| T / V | Chia phần DEV còn lại theo `User_ID` (StratifiedGroupKFold 4 phần) |
| Seeds | 13, 37, 71, 101, 131 (mỗi kết quả là trung bình ± SD qua 5 seed) |
| Mô hình | Logistic Regression, Decision Tree (max_depth 8), Random Forest (200 cây); D3 thêm hai biến thể "grown" |
| Thước đo | AP (chính), ROC-AUC, F1, Precision, Recall (ngưỡng 0,5) |

**Các đại lượng so sánh**

* `Δ_contam` = điểm nhánh bị nhiễm (trên tập đánh giá của nó) − điểm đối chứng trên V → mức **thổi phồng**.
* `Δ_clean` = điểm nhánh bị nhiễm trên H − điểm đối chứng trên H → leakage có giúp mô hình **thật** không.
* `Optimism Gap` = điểm báo cáo khi có leakage − điểm thật trên H.

## 2. Mười kịch bản rò rỉ

| Nhóm | Mã | Kịch bản | Vi phạm |
|---|---|---|---|
| Preprocessing | P1 | Scaler | `StandardScaler` fit trên T ∪ V |
| | P2 | Imputation | Bộ điền khuyết fit trên T ∪ V |
| | P3 | SMOTE | `SMOTENC` trên toàn DEV **trước** khi chia (tỷ lệ 1:10 và 1:1) |
| | P6 | Feature selection | `SelectKBest(k=10)` dùng nhãn của V |
| Feature | F2 | Noisy target proxy | Thêm biến nhị phân sinh từ nhãn (độ nhạy/FPR: 0,3/0,1 · 0,6/0,05 · 0,9/0,01) |
| | F3 | Post-event feature | Kết quả thanh tra sau giao dịch, độ phủ 10–80% |
| | F4 | Target encoding | Mã hóa theo nhãn có thấy `y_V` (V-label) hoặc không cross-fit (naive), với cột ít giá trị (low-card) và `User_ID` (high-card) |
| Duplicate / User | D1 | Duplicate | Chia theo dòng thay vì theo `Transaction_ID` |
| | U1 | User-level | Chia theo `Transaction_ID` thay vì `User_ID` |
| | D3 | Duplicate ratio | Chép q = 5/10/20% dòng của V vào tập huấn luyện |

Tổng cộng **585 lần huấn luyện** (150 Preprocessing + 225 Feature + 210 Duplicate).

## 3. Kết quả chính (AP, trung bình 5 seed)

| Kịch bản | Δ_contam LR | Δ_contam DT | Δ_contam RF | max \|Δ_clean\| |
|---|---|---|---|---|
| P1 Scaler | 0,000 | 0,000 | 0,000 | 0,000 |
| P2 Imputation | 0,000 | 0,000 | −0,001 | 0,001 |
| P3 SMOTE 1:10 | 0,051 | 0,449 | 0,508 | 0,001 |
| P3 SMOTE 1:1 | 0,496 | 0,881 | 0,924 | 0,001 |
| P6 Feature sel. | 0,003 | −0,001 | 0,000 | 0,001 |
| F2 (0,9 / 0,01) | 0,706 | 0,712 | 0,717 | 0,003 |
| F3 coverage 80% | 0,819 | 0,808 | 0,819 | 0,001 |
| F4 high-card naive | 0,122 | 0,100 | 0,109 | 0,004 |
| D1 Duplicate | 0,000 | 0,001 | 0,036 | 0,001 |
| D3 q = 20% | 0,002 | 0,005 | 0,227 | 0,003 |

Bảng đủ 21 cấu hình: `results/summary/summary_overview_ap.csv` và `summary_overview_rocauc.csv`.

**Kết luận:**
1. Rò rỉ *không có nhãn* (P1, P2) gần như vô hại trên bộ dữ liệu này.
2. Rò rỉ *mang thông tin nhãn* (P3, F2, F3, F4 naive) thổi phồng AP rất mạnh, tăng theo "liều lượng".
3. Duplicate leakage chỉ đáng kể với mô hình **ghi nhớ** được (Random Forest, các biến thể grown).
4. `Δ_clean` luôn nằm trong khoảng [−0,002; +0,004]: leakage **không** làm mô hình tốt hơn trên dữ liệu thật,
   nó chỉ làm **điểm báo cáo** sai.

## 4. Cấu trúc mã nguồn

```
.
├── data/fraud_detection.csv          # dữ liệu (SHA-256 được kiểm tra khi nạp)
├── src/
│   ├── config/settings.py            # đường dẫn, cột, seed, tham số mọi kịch bản
│   ├── data/loader.py                # nạp + làm sạch + kiểm tra mã băm, audit dữ liệu
│   ├── data/splitter.py              # CLEAN_HOLDOUT và chia T/V theo nhóm
│   ├── preprocessing/pipeline.py     # ScopedPreprocessor: chỉ định dòng nào được fit
│   ├── preprocessing/target_encoding.py
│   ├── models/classifiers.py         # LR, DT, RF (+ biến thể grown)
│   ├── evaluation/metrics.py         # AP, ROC-AUC, F1, Precision, Recall; Runner
│   ├── evaluation/paired.py          # Δ_contam, Δ_sameV, Δ_clean, Optimism Gap
│   ├── evaluation/overview.py        # bảng tổng hợp 21 cấu hình
│   ├── scenarios/
│   │   ├── common.py                 # bối cảnh dùng chung (dữ liệu + holdout)
│   │   ├── preprocessing_leakage.py  # P1, P2, P3, P6
│   │   ├── feature_leakage.py        # F2, F3, F4
│   │   └── duplicate_leakage.py      # D1, U1, D3
│   └── visualization/plots.py
├── tests/test_leakage_guards.py      # kiểm tra H và T/V không giao nhau
├── run_experiments.py                # chạy thực nghiệm -> results/<nhóm>/*.csv
├── plot_results.py                   # vẽ biểu đồ -> results/figures/*.png
└── requirements.txt
```

## 5. Cách chạy

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python -m pytest -q tests          # kiểm tra các hàng rào chống rò rỉ
python run_experiments.py          # ~10 phút với 2 nhân CPU (--quick: 1 seed; --groups feature: 1 nhóm)
python plot_results.py             # 16 biểu đồ trong results/figures/
```

Mỗi nhóm ghi ra `results/<nhóm>/`: `*_results_raw.csv`, `*_paired_deltas.csv`, `*_summary.csv`,
`*_diagnostics.json`, `run_metadata.json` (mã băm dữ liệu, seed, tham số, phiên bản thư viện).

**Tái lập:** với cùng phiên bản thư viện (scikit-learn 1.9.1, imbalanced-learn 0.14.2), các nhóm Feature và
Duplicate cho kết quả trùng khớp với notebook gốc. Riêng P3 (SMOTENC) có thể lệch nhẹ (< 0,01 AP) giữa
các hệ điều hành do khác biệt số học khi tìm láng giềng gần nhất; kết luận không đổi.
