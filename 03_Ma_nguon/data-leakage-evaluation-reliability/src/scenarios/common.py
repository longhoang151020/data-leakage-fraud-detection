"""Bối cảnh dùng chung cho mọi kịch bản: dữ liệu đã làm sạch + CLEAN_HOLDOUT cố định."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config.settings import SEEDS, TID_COL, USER_COL
from src.data.loader import load_data
from src.data.splitter import dev_split, holdout_split


@dataclass
class Context:
    df: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray
    users: np.ndarray
    tids: np.ndarray
    dev_idx: np.ndarray
    h_idx: np.ndarray
    seeds: list

    def user_split(self, seed):
        """Phân hoạch T/V chuẩn: theo User_ID (dùng cho mọi nhánh đối chứng, trừ D1)."""
        T, V = dev_split(self.X, self.y, self.dev_idx, seed, self.users)
        assert set(self.users[T]).isdisjoint(self.users[V])
        return T, V


def build_context(seeds=SEEDS) -> Context:
    df, X, y = load_data()
    users = df[USER_COL].to_numpy()
    tids = df[TID_COL].to_numpy()
    dev_idx, h_idx = holdout_split(X, y, users)
    # Pass test: không cặp bản sao (cùng Transaction_ID) nào vắt qua DEV/H
    assert set(tids[dev_idx]).isdisjoint(tids[h_idx]), "Transaction_ID trùng qua CLEAN_HOLDOUT"
    return Context(df, X, y, users, tids, dev_idx, h_idx, list(seeds))
