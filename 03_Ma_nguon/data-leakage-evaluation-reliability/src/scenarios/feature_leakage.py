"""Feature Leakage: F2 (Noisy Target proxy), F3 (Post-event Feature), F4 (Target Encoding).

Không có đặc trưng rò rỉ nào được sinh từ nhãn của CLEAN_HOLDOUT. Trên H áp dụng chính sách
triển khai: proxy z = 0 (F2), "chưa thanh tra" (F3). Tập V_deploy = V với đặc trưng rò rỉ bị che.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import mutual_info_score

from src.config.settings import (CAT_COLS, CONTAMINATED_EVAL as CONT, CONTROL_VALID as CTRL, F2_LEVELS,
                                 F3_COVERAGES, F4_SETS, MODELS, USER_COL)
from src.evaluation.metrics import Runner
from src.preprocessing.pipeline import ScopedPreprocessor
from src.preprocessing.target_encoding import fit_on, fit_oof


def run(ctx, log=print):
    X, y, H, DEV = ctx.X, ctx.y, ctx.h_idx, ctx.dev_idx
    runner, diag = Runner(), []
    splits, xa = {}, {}

    # ---------------- CONTROL_VALID cho F2, F3: chỉ 9 đặc trưng hợp lệ
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        splits[seed] = (T, V)
        xa[seed] = ScopedPreprocessor(T).fit(X).transform(X)
        Xa = xa[seed]
        for m in MODELS:
            for scen in ["F2", "F3"]:
                runner.fit_eval(scen, "-", CTRL, m, seed, Xa[T], y[T],
                                {"V": (Xa[V], y[V]), "V_deploy": (Xa[V], y[V]), "H": (Xa[H], y[H])})
    log(f"  control F2/F3: {time.perf_counter() - t0:.1f}s")

    # ---------------- F2: proxy nhị phân z sinh từ nhãn với độ nhạy s và FPR f
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = splits[seed]; Xa = xa[seed]
        u = np.random.default_rng([seed, 2]).random(len(X))     # dùng chung mọi mức -> các mức lồng nhau
        for sens, fpr in F2_LEVELS:
            level = f"sens={sens}, fpr={fpr}"
            z = np.full(len(X), np.nan)
            z[DEV] = (u[DEV] < np.where(y[DEV] == 1, sens, fpr)).astype(float)
            assert np.isnan(z[H]).all()                          # không có z cho H
            zf = np.nan_to_num(z, nan=0.0)                       # chính sách triển khai: z = 0

            def add(idx, col):
                return np.column_stack([Xa[idx], col])

            for m in MODELS:
                runner.fit_eval("F2", level, CONT, m, seed, add(T, zf[T]), y[T],
                                {"V": (add(V, zf[V]), y[V]),
                                 "V_deploy": (add(V, np.zeros(len(V))), y[V]),
                                 "H": (add(H, np.zeros(len(H))), y[H])})
            zd, yd = z[DEV], y[DEV]
            diag.append({"scenario": "F2", "seed": seed, "level": level,
                         "realized_sensitivity": zd[yd == 1].mean(), "realized_fpr": zd[yd == 0].mean(),
                         "ppv": yd[zd == 1].mean(), "mutual_info_nats": mutual_info_score(yd, zd)})
    log(f"  F2: {time.perf_counter() - t0:.1f}s")

    # ---------------- F3: Investigation_Result (kết quả thanh tra sau giao dịch)
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = splits[seed]; Xa = xa[seed]
        u = np.random.default_rng([seed, 3]).random(len(X))
        for cov in F3_COVERAGES:
            level = f"coverage={int(cov * 100)}%"
            audited = np.zeros(len(X), bool)
            audited[DEV] = u[DEV] < cov                          # chọn độc lập với nhãn
            assert not audited[H].any()                          # H chưa từng được thanh tra
            F = np.column_stack([audited & (y == 1), audited & (y == 0)]).astype(float)

            def add(idx, cols):
                return np.column_stack([Xa[idx], cols])

            for m in MODELS:
                runner.fit_eval("F3", level, CONT, m, seed, add(T, F[T]), y[T],
                                {"V": (add(V, F[V]), y[V]),
                                 "V_deploy": (add(V, np.zeros((len(V), 2))), y[V]),
                                 "H": (add(H, F[H]), y[H])})
            diag.append({"scenario": "F3", "seed": seed, "level": level,
                         "realized_coverage_DEV": audited[DEV].mean(),
                         "train_rows_flagged_fraud": int(F[T, 0].sum())})
    log(f"  F3: {time.perf_counter() - t0:.1f}s")

    # ---------------- F4: Target Encoding
    t0 = time.perf_counter()
    Xcat = ctx.df[CAT_COLS].copy()
    Xcat[USER_COL] = ctx.df[USER_COL].astype(str)
    for seed in ctx.seeds:
        T, V = splits[seed]
        Xnum = ScopedPreprocessor(T, cat_cols=[]).fit(X).transform(X)
        for card, cols in F4_SETS.items():
            te_T, T_oof = fit_oof(Xcat, y, T, cols, seed)                    # cross-fitting trong T
            V_c, H_c = te_T.transform(Xcat.iloc[V][cols]), te_T.transform(Xcat.iloc[H][cols])
            te_D = fit_on(Xcat, y, DEV, cols, seed)                         # ánh xạ thấy y_V (không y_H)
            T_n, V_l, H_l = (te_D.transform(Xcat.iloc[i][cols]) for i in (T, V, H))

            def s(idx, E):
                return np.column_stack([Xnum[idx], E])

            for m in MODELS:
                runner.fit_eval("F4", card, CTRL, m, seed, s(T, T_oof), y[T],
                                {"V": (s(V, V_c), y[V]), "H": (s(H, H_c), y[H])})
                runner.fit_eval("F4", f"{card} | V-label", CONT, m, seed, s(T, T_oof), y[T],
                                {"V": (s(V, V_l), y[V]), "H": (s(H, H_l), y[H])})
                runner.fit_eval("F4", f"{card} | naive", CONT, m, seed, s(T, T_n), y[T],
                                {"V": (s(V, V_l), y[V]), "H": (s(H, H_l), y[H])})
            if card == "high-card":
                j = cols.index(USER_COL)

                def corr(a, b):
                    return np.nan if np.std(a) == 0 else np.corrcoef(a, b)[0, 1]

                diag.append({"scenario": "F4", "seed": seed, "level": card,
                             "corr_encUser_yV_Vlabel": corr(V_l[:, j], y[V]),
                             "corr_encUser_yT_oof": corr(T_oof[:, j], y[T]),
                             "corr_encUser_yT_naive": corr(T_n[:, j], y[T])})
    log(f"  F4: {time.perf_counter() - t0:.1f}s")
    return runner.frame(), diag
