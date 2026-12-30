"""Tiền xử lý có kiểm soát phạm vi fit (fit scope).

Đây là biến can thiệp của các kịch bản Preprocessing Leakage: chỉ định chính xác những dòng
nào được dùng để fit bộ điền khuyết và bộ chuẩn hóa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import CAT_COLS, NUM_COLS


class ScopedPreprocessor:
    """Imputer (trung vị cho cột số, mode cho cột phân loại) và One-Hot fit trên ``impute_rows``;
    StandardScaler fit trên ``scale_rows`` (mặc định = ``impute_rows``).

    Pipeline chuẩn (CONTROL_VALID): ``impute_rows = scale_rows = T``.
    """

    def __init__(self, impute_rows, scale_rows=None, num_cols=NUM_COLS, cat_cols=CAT_COLS):
        self.impute_rows = np.asarray(impute_rows)
        self.scale_rows = np.asarray(impute_rows if scale_rows is None else scale_rows)
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)

    def fit(self, X: pd.DataFrame):
        Xi = X.iloc[self.impute_rows]
        self.num_imp = SimpleImputer(strategy="median").fit(Xi[self.num_cols])
        self.scaler = StandardScaler().fit(
            self.num_imp.transform(X.iloc[self.scale_rows][self.num_cols]).astype(float))
        if self.cat_cols:
            self.cat_imp = SimpleImputer(strategy="most_frequent").fit(Xi[self.cat_cols])
            self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                self.cat_imp.transform(Xi[self.cat_cols]))
            cat_names = list(self.ohe.get_feature_names_out(self.cat_cols))
        else:
            cat_names = []
        self.feature_names_ = self.num_cols + cat_names
        return self

    # Bước 1: chỉ điền khuyết, giữ dạng bảng gốc (dùng cho SMOTENC ở P3)
    def impute(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = [pd.DataFrame(self.num_imp.transform(X[self.num_cols]), columns=self.num_cols)]
        if self.cat_cols:
            parts.append(pd.DataFrame(self.cat_imp.transform(X[self.cat_cols]), columns=self.cat_cols))
        return pd.concat(parts, axis=1)

    # Bước 2: chuẩn hóa cột số + One-Hot cột phân loại trên dữ liệu đã điền khuyết
    def encode(self, Xi: pd.DataFrame) -> np.ndarray:
        parts = [self.scaler.transform(Xi[self.num_cols].to_numpy(dtype=float))]
        if self.cat_cols:
            parts.append(self.ohe.transform(Xi[self.cat_cols]))
        return np.hstack(parts)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.encode(self.impute(X))

    def stats(self) -> dict:
        out = {"num_median": dict(zip(self.num_cols, self.num_imp.statistics_)),
               "scaler_mean": dict(zip(self.num_cols, self.scaler.mean_)),
               "scaler_scale": dict(zip(self.num_cols, self.scaler.scale_))}
        if self.cat_cols:
            out["cat_mode"] = dict(zip(self.cat_cols, self.cat_imp.statistics_))
        return out
