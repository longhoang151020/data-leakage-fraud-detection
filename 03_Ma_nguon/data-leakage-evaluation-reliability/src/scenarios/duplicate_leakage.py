"""Duplicate / User-level Leakage: D1 (bản sao khi chia ngẫu nhiên), U1 (cùng User_ID ở hai phía),
D3 (chép q% dòng V vào tập huấn luyện, phân tích theo liều lượng).

Ba cách chia lồng nhau: theo User_ID ⊃ theo Transaction_ID ⊃ theo dòng.
"""
from __future__ import annotations

import time

import numpy as np

from src.config.settings import CONTAMINATED_EVAL as CONT, CONTROL_VALID as CTRL, D3_Q, GROWN_MODELS, MODELS
from src.data.splitter import dev_split
from src.evaluation.metrics import Runner
from src.preprocessing.pipeline import ScopedPreprocessor

# (kịch bản, nhánh) -> cách chia T/V
DESIGN = {("U1", CTRL): "user", ("U1", CONT): "tid",
          ("D1", CTRL): "tid", ("D1", CONT): "row"}


def run(ctx, log=print):
    X, y, H, DEV = ctx.X, ctx.y, ctx.h_idx, ctx.dev_idx
    users, tids = ctx.users, ctx.tids
    runner, diag = Runner(), []
    split_groups = {"user": users, "tid": tids, "row": None}

    # ---------------- D1, U1
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        splits = {k: dev_split(X, y, DEV, seed, g) for k, g in split_groups.items()}
        assert set(users[splits["user"][0]]).isdisjoint(users[splits["user"][1]])
        assert set(tids[splits["tid"][0]]).isdisjoint(tids[splits["tid"][1]])
        for k, (T, V) in splits.items():
            crossed_tid = np.isin(tids[V], tids[T])
            crossed_user = np.isin(users[V], users[T])
            diag.append({"scenario": "split", "seed": seed, "split": k, "T_rows": len(T), "V_rows": len(V),
                         "V_fraud_pct": y[V].mean() * 100,
                         "V_rows_with_duplicate_in_T": int(crossed_tid.sum()),
                         "V_rows_with_duplicate_in_T_fraud": int((crossed_tid & (y[V] == 1)).sum()),
                         "V_rows_user_in_T_pct": crossed_user.mean() * 100})
        pre = {k: ScopedPreprocessor(T).fit(X) for k, (T, V) in splits.items()}
        for (scen, branch), k in DESIGN.items():
            T, V = splits[k]
            Xa = pre[k].transform(X)
            ev = {"V": (Xa[V], y[V]), "H": (Xa[H], y[H])}
            if scen == "D1" and branch == CONT:
                crossed = np.isin(tids[V], tids[T])
                ev["V_without_crossed"] = (Xa[V][~crossed], y[V][~crossed])
                ev["V_crossed_only"] = (Xa[V][crossed], y[V][crossed])
            for m in MODELS:
                runner.fit_eval(scen, "-", branch, m, seed, Xa[T], y[T], ev, {"split": k})
    log(f"  D1/U1: {time.perf_counter() - t0:.1f}s")

    # ---------------- D3: chép q% dòng V (phân tầng theo lớp) vào T;
    # nhánh đối chứng chép cùng số dòng của T để giữ nguyên kích thước và tỷ lệ gian lận.
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        Xa = ScopedPreprocessor(T).fit(X).transform(X)
        for q in D3_Q:
            level = f"q={int(q * 100)}%"
            rng = np.random.default_rng([seed, int(q * 100), 4])
            leak_pos, ctrl_rows = [], []
            for cls in (0, 1):
                v_cls = np.where(y[V] == cls)[0]
                n = int(round(q * len(v_cls)))
                leak_pos.append(rng.choice(v_cls, n, replace=False))
                ctrl_rows.append(rng.choice(T[y[T] == cls], n, replace=False))
            leak_pos = np.sort(np.concatenate(leak_pos))
            leak_rows = V[leak_pos]
            ctrl_rows = np.concatenate(ctrl_rows)
            assert not set(leak_rows) & set(H) and not set(ctrl_rows) & set(V)
            mask = np.zeros(len(V), bool); mask[leak_pos] = True
            ev = {"V": (Xa[V], y[V]), "V_leaked": (Xa[V][mask], y[V][mask]),
                  "V_rest": (Xa[V][~mask], y[V][~mask]), "H": (Xa[H], y[H])}
            T_leak = np.concatenate([T, leak_rows]); T_ctrl = np.concatenate([T, ctrl_rows])
            for m in MODELS + GROWN_MODELS:
                runner.fit_eval("D3", level, CONT, m, seed, Xa[T_leak], y[T_leak], ev,
                                {"n_clones": len(leak_rows)})
                runner.fit_eval("D3", level, CTRL, m, seed, Xa[T_ctrl], y[T_ctrl], ev,
                                {"n_clones": len(ctrl_rows)})
            diag.append({"scenario": "D3", "seed": seed, "level": level, "n_V_leaked": len(leak_rows),
                         "n_V_leaked_fraud": int(y[leak_rows].sum()),
                         "V_leaked_share_pct": len(leak_rows) / len(V) * 100})
    log(f"  D3: {time.perf_counter() - t0:.1f}s")
    return runner.frame(), diag


def d3_subset_deltas(res):
    """ΔAP, ΔROC-AUC, ΔRecall (bị nhiễm − đối chứng) trên V_leaked, V_rest và V."""
    import pandas as pd
    rows = []
    for (lvl, m, s), g in res[res.scenario == "D3"].groupby(["level", "model", "seed"]):
        def get(b, e, k):
            return g[(g.branch == b) & (g.eval_set == e)][k].iloc[0]
        for e in ["V_leaked", "V_rest", "V"]:
            rows.append({"level": lvl, "model": m, "seed": s, "eval_set": e,
                         "ΔAP": get(CONT, e, "AP") - get(CTRL, e, "AP"),
                         "ΔROC_AUC": get(CONT, e, "ROC_AUC") - get(CTRL, e, "ROC_AUC"),
                         "ΔRecall": get(CONT, e, "Recall") - get(CTRL, e, "Recall")})
    return pd.DataFrame(rows)
