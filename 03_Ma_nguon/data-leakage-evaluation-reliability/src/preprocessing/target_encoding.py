"""Target Encoding cho kịch bản F4.

- ``fit_oof``: cross-fitting (out-of-fold) trong T — cách làm đúng;
- ``fit_on``: fit một lần trên các dòng được chỉ định, không cross-fitting.
"""
from __future__ import annotations

from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder


def make_encoder(seed: int) -> TargetEncoder:
    return TargetEncoder(target_type="binary", smooth="auto", cv=KFold(5, shuffle=True, random_state=seed))


def fit_oof(Xcat, y, rows, cols, seed):
    """Trả về (encoder, giá trị mã hóa OOF cho ``rows``)."""
    enc = make_encoder(seed)
    encoded = enc.fit_transform(Xcat.iloc[rows][cols], y[rows])
    return enc, encoded


def fit_on(Xcat, y, rows, cols, seed):
    """Fit ánh xạ trên ``rows`` (không cross-fitting)."""
    return make_encoder(seed).fit(Xcat.iloc[rows][cols], y[rows])
