"""Cấu hình cố định của thực nghiệm (chốt trước khi chạy, không chỉnh theo kết quả)."""
from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------ đường dẫn
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "fraud_detection.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
SUMMARY_DIR = RESULTS_DIR / "summary"
DATASET_SHA256 = "9a009cd6d20720b2faed8a8b4d5eb45d99008d6bc4fc77dd9b5a104166c62b9d"

# ------------------------------------------------------------------ dữ liệu
TARGET = "Fraudulent"
USER_COL = "User_ID"
TID_COL = "Transaction_ID"
NUM_COLS = ["Transaction_Amount", "Time_of_Transaction", "Account_Age",
            "Number_of_Transactions_Last_24H", "Previous_Fraudulent_Transactions"]
CAT_COLS = ["Transaction_Type", "Device_Used", "Location", "Payment_Method"]
# Giá trị "bẩn" không phải NaN nhưng không hợp lệ -> chuyển thành NaN
DIRTY_VALUES = {"Device_Used": "Unknown Device", "Payment_Method": "Invalid Method"}

# ------------------------------------------------------------------ vai trò dữ liệu (theo README)
CONTROL_VALID = "control"          # pipeline chuẩn: mọi bước fit chỉ trên T
CONTAMINATED_EVAL = "contaminated"  # pipeline vi phạm đúng một quy tắc
CLEAN_HOLDOUT = "H"                # 20% dữ liệu, tách theo User_ID, bất biến

# ------------------------------------------------------------------ phân hoạch
HOLDOUT_SEED = 2026
HOLDOUT_FOLDS = 5      # 1/5 = 20% làm clean holdout
DEV_FOLDS = 4          # T/V ≈ 75/25 trong development pool
SEEDS = [13, 37, 71, 101, 131]

# ------------------------------------------------------------------ mô hình & đánh giá
MODELS = ["logistic_regression", "decision_tree", "random_forest"]
GROWN_MODELS = ["decision_tree_grown", "random_forest_grown"]   # chỉ dùng cho phân tích phụ D3
THRESHOLD = 0.5
METRICS = ["AP", "ROC_AUC", "F1", "Precision", "Recall"]

# ------------------------------------------------------------------ tham số kịch bản
# Preprocessing Leakage
SMOTE_RATIOS = [0.1, 1.0]        # minority:majority = 1:10 và 1:1
SMOTE_K = 5
SELECT_K = 10                    # P6: số đặc trưng giữ lại
# Feature Leakage
F2_LEVELS = [(0.3, 0.10), (0.6, 0.05), (0.9, 0.01)]   # (độ nhạy, FPR) của proxy nhãn
F3_COVERAGES = [0.10, 0.30, 0.50, 0.80]               # độ phủ thanh tra
F4_SETS = {"low-card": CAT_COLS, "high-card": CAT_COLS + [USER_COL]}
# Duplicate / User-level Leakage
D3_Q = [0.05, 0.10, 0.20]        # tỷ lệ dòng V bị chép vào tập huấn luyện

# ------------------------------------------------------------------ nhãn hiển thị
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
                "random_forest": "Random Forest", "decision_tree_grown": "Decision Tree (grown)",
                "random_forest_grown": "Random Forest (grown)"}
MODEL_COLORS = {"logistic_regression": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894",
                "decision_tree_grown": "#f2a600", "random_forest_grown": "#ee7fac"}

# Mỗi kịch bản: tập đánh giá "bị nhiễm" mà người mắc lỗi sẽ báo cáo,
# và V của hai nhánh có cùng quần thể hay không (để tính Δ_sameV).
CONTAM_EVAL = {"P1": "V", "P2": "V", "P3": "V_contam", "P6": "V",
               "F2": "V", "F3": "V", "F4": "V",
               "D1": "V", "U1": "V", "D3": "V"}
COMPARABLE_V = {"P1": True, "P2": True, "P3": True, "P6": True,
                "F2": True, "F3": True, "F4": True,
                "D1": False, "U1": False, "D3": True}

GROUPS = {
    "preprocessing": ["P1", "P2", "P3", "P6"],
    "feature": ["F2", "F3", "F4"],
    "duplicate": ["D1", "U1", "D3"],
}
SCENARIO_NAMES = {
    "P1": "Scaler fit trên T∪V", "P2": "Imputer fit trên T∪V", "P3": "SMOTE trước khi chia",
    "P6": "Chọn đặc trưng bằng nhãn V", "F2": "Proxy nhãn nhiễu (Noisy Target)",
    "F3": "Đặc trưng hậu sự kiện (Post-event)", "F4": "Target Encoding",
    "D1": "Chia ngẫu nhiên theo dòng (bản sao)", "U1": "Cùng User_ID ở hai phía",
    "D3": "Chép q% dòng V vào tập huấn luyện",
}
