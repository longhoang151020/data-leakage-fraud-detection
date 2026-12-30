"""Chia dữ liệu: clean holdout H và các phân hoạch T/V trong development pool."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.config.settings import DEV_FOLDS, HOLDOUT_FOLDS, HOLDOUT_SEED


def holdout_split(X, y, users, seed: int = HOLDOUT_SEED):
    """Tách CLEAN_HOLDOUT (20%) theo User_ID, phân tầng theo nhãn.

    Trả về (dev_idx, h_idx) đã sắp xếp. Không người dùng nào nằm ở cả hai phía; vì mọi cặp
    bản sao cùng Transaction_ID đều thuộc cùng một người dùng, không cặp bản sao nào vắt qua H.
    """
    sgkf = StratifiedGroupKFold(n_splits=HOLDOUT_FOLDS, shuffle=True, random_state=seed)
    dev, h = next(sgkf.split(X, y, users))
    dev, h = np.sort(dev), np.sort(h)
    assert set(users[dev]).isdisjoint(users[h]), "User xuất hiện ở cả DEV và H"
    assert len(dev) + len(h) == len(y)
    return dev, h


def dev_split(X, y, dev_idx, seed: int, groups=None):
    """Chia development pool thành T/V ≈ 75/25, phân tầng theo nhãn.

    groups=None  -> chia ngẫu nhiên theo dòng (StratifiedKFold) — dùng cho nhánh bị nhiễm của D1;
    groups=array -> không nhóm nào nằm ở cả T và V (StratifiedGroupKFold).
    """
    Xd, yd = X.iloc[dev_idx], y[dev_idx]
    if groups is None:
        tr, va = next(StratifiedKFold(n_splits=DEV_FOLDS, shuffle=True, random_state=seed).split(Xd, yd))
    else:
        tr, va = next(StratifiedGroupKFold(n_splits=DEV_FOLDS, shuffle=True, random_state=seed)
                      .split(Xd, yd, groups[dev_idx]))
    return np.sort(dev_idx[tr]), np.sort(dev_idx[va])
