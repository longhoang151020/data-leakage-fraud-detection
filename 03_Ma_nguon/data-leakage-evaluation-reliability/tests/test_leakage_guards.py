"""Kiểm tra các "hàng rào" chống rò rỉ của pipeline chuẩn (chạy: python -m pytest -q)."""
import numpy as np

from src.data.splitter import dev_split
from src.preprocessing.pipeline import ScopedPreprocessor
from src.scenarios.common import build_context

CTX = build_context(seeds=[13])


def test_holdout_is_group_disjoint():
    assert set(CTX.users[CTX.dev_idx]).isdisjoint(CTX.users[CTX.h_idx])
    assert set(CTX.tids[CTX.dev_idx]).isdisjoint(CTX.tids[CTX.h_idx])
    assert abs(len(CTX.h_idx) / len(CTX.y) - 0.2) < 0.01


def test_user_split_is_group_disjoint():
    T, V = CTX.user_split(13)
    assert set(CTX.users[T]).isdisjoint(CTX.users[V])
    assert not (set(T) | set(V)) & set(CTX.h_idx)


def test_tid_split_has_no_crossed_duplicates():
    T, V = dev_split(CTX.X, CTX.y, CTX.dev_idx, 13, CTX.tids)
    assert not np.isin(CTX.tids[V], CTX.tids[T]).any()


def test_control_preprocessor_fits_on_train_only():
    T, V = CTX.user_split(13)
    pre = ScopedPreprocessor(T).fit(CTX.X)
    assert set(pre.impute_rows) <= set(T) and set(pre.scale_rows) <= set(T)
    assert pre.transform(CTX.X).shape == (len(CTX.y), len(pre.feature_names_))
