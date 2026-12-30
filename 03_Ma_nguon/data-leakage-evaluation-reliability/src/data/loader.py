"""Đọc và làm sạch bộ Fraud Detection Dataset."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.config.settings import (CAT_COLS, DATA_PATH, DATASET_SHA256, DIRTY_VALUES, NUM_COLS, TARGET,
                                 TID_COL, USER_COL)


def sha256(path=DATA_PATH) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(path=DATA_PATH, check_hash: bool = True):
    """Trả về (df, X, y).

    - thêm cột ``source_row_id`` (chỉ để truy vết, không làm đặc trưng);
    - chuyển các giá trị "bẩn" (``Unknown Device``, ``Invalid Method``) thành NaN;
    - X gồm 5 cột số + 4 cột phân loại; y là nhãn ``Fraudulent`` (1 = gian lận).
    """
    if check_hash:
        got = sha256(path)
        if got != DATASET_SHA256:
            raise ValueError(f"SHA-256 của dữ liệu không khớp: {got}")
    df = pd.read_csv(path)
    df.insert(0, "source_row_id", np.arange(len(df)))
    for c in CAT_COLS:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    for col, bad in DIRTY_VALUES.items():
        df.loc[df[col] == bad, col] = np.nan
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET].to_numpy()
    return df, X, y


def audit(df: pd.DataFrame, path=DATA_PATH) -> dict:
    """Các con số kiểm toán chính (dùng để in ra khi chạy).

    Bản sao "giống hệt" được đếm trên dữ liệu gốc (trước khi đổi giá trị bẩn thành NaN).
    """
    raw = pd.read_csv(path)
    vc = raw[TID_COL].value_counts()
    dup_ids = vc[vc > 1].index
    pairs = raw[raw[TID_COL].isin(dup_ids)]
    cols = list(raw.columns)
    exact = int((pairs.groupby(TID_COL)[cols].nunique(dropna=False).max(axis=1) == 1).sum())
    return {
        "rows": len(df),
        "fraud_rate": float(df[TARGET].mean()),
        "n_users": int(df[USER_COL].nunique()),
        "duplicate_transaction_ids": int(len(dup_ids)),
        "exact_duplicate_pairs": exact,
        "near_duplicate_pairs": int(len(dup_ids)) - exact,
        "missing_by_column": df[NUM_COLS + CAT_COLS].isna().sum().to_dict(),
    }
