"""Preprocessing Leakage: P1 (Scaler), P2 (Imputation), P3 (SMOTE), P6 (Supervised Feature Selection).

Nhánh đối chứng (CONTROL_VALID): mọi bước fit chỉ trên T.
Nhánh bị nhiễm (CONTAMINATED_EVAL): vi phạm đúng một quy tắc, mọi thứ khác giữ nguyên.
"""
from __future__ import annotations

import time

import numpy as np
from imblearn.over_sampling import SMOTENC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import NearestNeighbors

from src.config.settings import (CAT_COLS, CONTAMINATED_EVAL as CONT, CONTROL_VALID as CTRL, MODELS, NUM_COLS,
                                 SELECT_K, SMOTE_K, SMOTE_RATIOS, THRESHOLD)
from src.evaluation.metrics import Runner
from src.preprocessing.pipeline import ScopedPreprocessor


def run(ctx, log=print):
    X, y, H = ctx.X, ctx.y, ctx.h_idx
    runner, diag = Runner(), []
    base_pre = {}

    # ---------------- Baseline (CONTROL_VALID) dùng chung cho P1 và P2
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        pre = ScopedPreprocessor(impute_rows=T, scale_rows=T).fit(X)
        assert set(pre.impute_rows) <= set(T) and set(pre.scale_rows) <= set(T)
        base_pre[seed] = pre
        Xa = pre.transform(X)
        for m in MODELS:
            for scen in ["P1", "P2"]:
                runner.fit_eval(scen, "-", CTRL, m, seed, Xa[T], y[T],
                                {"V": (Xa[V], y[V]), "H": (Xa[H], y[H])},
                                {"impute_scope": "T", "scale_scope": "T"}, keep_scores=True)
    log(f"  baseline: {time.perf_counter() - t0:.1f}s")

    # ---------------- P1: StandardScaler fit trên T ∪ V
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        TV = np.concatenate([T, V])
        pre = ScopedPreprocessor(impute_rows=T, scale_rows=TV).fit(X)
        assert set(pre.scale_rows) == set(T) | set(V) and not set(pre.scale_rows) & set(H)
        Xa = pre.transform(X)
        for m in MODELS:
            runner.fit_eval("P1", "-", CONT, m, seed, Xa[T], y[T],
                            {"V": (Xa[V], y[V]), "H": (Xa[H], y[H])},
                            {"impute_scope": "T", "scale_scope": "T+V"}, keep_scores=True)
        b, c = base_pre[seed].stats(), pre.stats()
        for col in NUM_COLS:
            diag.append({"scenario": "P1", "seed": seed, "feature": col,
                         "mean_T": b["scaler_mean"][col], "mean_TV": c["scaler_mean"][col],
                         "scale_T": b["scaler_scale"][col], "scale_TV": c["scaler_scale"][col]})
    log(f"  P1: {time.perf_counter() - t0:.1f}s")

    # ---------------- P2: Imputer fit trên T ∪ V
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        TV = np.concatenate([T, V])
        pre = ScopedPreprocessor(impute_rows=TV, scale_rows=T).fit(X)
        assert set(pre.impute_rows) == set(T) | set(V) and not set(pre.impute_rows) & set(H)
        Xa = pre.transform(X)
        for m in MODELS:
            runner.fit_eval("P2", "-", CONT, m, seed, Xa[T], y[T],
                            {"V": (Xa[V], y[V]), "H": (Xa[H], y[H])},
                            {"impute_scope": "T+V", "scale_scope": "T"}, keep_scores=True)
        b, c = base_pre[seed].stats(), pre.stats()
        for col in NUM_COLS:
            diag.append({"scenario": "P2", "seed": seed, "feature": col,
                         "median_T": b["num_median"][col], "median_TV": c["num_median"][col]})
        for col in CAT_COLS:
            diag.append({"scenario": "P2", "seed": seed, "feature": col,
                         "mode_T": b["cat_mode"][col], "mode_TV": c["cat_mode"][col]})
    log(f"  P2: {time.perf_counter() - t0:.1f}s")

    # So sánh điểm dự đoán trên V giữa hai nhánh (P1, P2)
    for scen in ["P1", "P2"]:
        for m in MODELS:
            for s in ctx.seeds:
                a = runner.scores[(scen, "-", CTRL, m, s, "V")]
                b = runner.scores[(scen, "-", CONT, m, s, "V")]
                diag.append({"scenario": f"{scen}_pred_diff", "model": m, "seed": s,
                             "max_abs_diff": float(np.abs(a - b).max()),
                             "mean_abs_diff": float(np.abs(a - b).mean()),
                             "label_flips": int(((a >= THRESHOLD) != (b >= THRESHOLD)).sum())})
    runner.scores.clear()

    # ---------------- P3: SMOTE (SMOTENC) trước khi chia
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        pre = base_pre[seed]
        Xi = pre.impute(X)          # đã điền khuyết, chưa scale/one-hot
        Xa = pre.encode(Xi)
        cat_idx = [Xi.columns.get_loc(c) for c in CAT_COLS]
        for ratio in SMOTE_RATIOS:
            level = f"1:{round(1 / ratio)}"

            def smote():
                return SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio,
                               k_neighbors=SMOTE_K, random_state=seed)

            # CONTROL_VALID: SMOTENC chỉ trên T, chấm trên V gốc
            Xr_i, yr = smote().fit_resample(Xi.iloc[T].reset_index(drop=True), y[T])
            Xr = pre.encode(Xr_i)
            for m in MODELS:
                runner.fit_eval("P3", level, CTRL, m, seed, Xr, yr,
                                {"V": (Xa[V], y[V]), "H": (Xa[H], y[H])},
                                {"smote_scope": "T", "n_synthetic_train": len(yr) - len(T)},
                                class_weight=None)

            # CONTAMINATED_EVAL: SMOTENC trên toàn DEV trước khi chia.
            # Dòng thật giữ nguyên vị trí T/V; điểm tổng hợp chia ngẫu nhiên vào T' và V'.
            dev_order = np.concatenate([T, V])
            is_val_real = np.r_[np.zeros(len(T), bool), np.ones(len(V), bool)]
            Xd_i, yd = smote().fit_resample(Xi.iloc[dev_order].reset_index(drop=True), y[dev_order])
            Xd = pre.encode(Xd_i)
            n_real = len(dev_order)
            assert np.allclose(Xd[:n_real], Xa[dev_order])     # imblearn giữ dòng thật ở đầu
            X_syn, y_syn = Xd[n_real:], yd[n_real:]
            rng = np.random.default_rng(seed)
            syn_to_val = rng.random(len(y_syn)) < len(V) / n_real
            X_Tp = np.vstack([Xa[T], X_syn[~syn_to_val]]); y_Tp = np.r_[y[T], y_syn[~syn_to_val]]
            X_Vp = np.vstack([Xa[V], X_syn[syn_to_val]]); y_Vp = np.r_[y[V], y_syn[syn_to_val]]

            # Chẩn đoán giao thoa: điểm tổng hợp trong T' gần giao dịch gian lận thật nào nhất?
            fraud_real = np.where(yd[:n_real] == 1)[0]
            nn = NearestNeighbors(n_neighbors=1).fit(Xd[fraud_real])
            _, nearest = nn.kneighbors(X_syn[~syn_to_val])
            crossover = is_val_real[fraud_real[nearest[:, 0]]].mean()

            for m in MODELS:
                runner.fit_eval("P3", level, CONT, m, seed, X_Tp, y_Tp,
                                {"V_contam": (X_Vp, y_Vp), "V": (Xa[V], y[V]), "H": (Xa[H], y[H])},
                                {"smote_scope": "DEV (trước khi chia)",
                                 "n_synthetic_train": int((~syn_to_val).sum())},
                                class_weight=None)
            diag.append({"scenario": "P3", "seed": seed, "level": level,
                         "n_synthetic_total": len(y_syn), "n_synthetic_in_Tprime": int((~syn_to_val).sum()),
                         "n_synthetic_in_Vprime": int(syn_to_val.sum()),
                         "V_prevalence": float(y[V].mean()), "Vprime_prevalence": float(y_Vp.mean()),
                         "Tprime_synthetic_nearest_fraud_in_V": float(crossover)})
    log(f"  P3: {time.perf_counter() - t0:.1f}s")

    # ---------------- P6: chọn đặc trưng có giám sát dùng nhãn V
    t0 = time.perf_counter()
    for seed in ctx.seeds:
        T, V = ctx.user_split(seed)
        TV = np.concatenate([T, V])
        pre = base_pre[seed]
        Xa = pre.transform(X)
        names = np.array(pre.feature_names_)
        selected = {}
        for branch, rows_sel in [(CTRL, T), (CONT, TV)]:
            sel = SelectKBest(f_classif, k=SELECT_K).fit(Xa[rows_sel], y[rows_sel])
            assert not set(rows_sel) & set(H)
            mask = sel.get_support()
            selected[branch] = set(names[mask])
            for m in MODELS:
                runner.fit_eval("P6", f"k={SELECT_K}", branch, m, seed, Xa[T][:, mask], y[T],
                                {"V": (Xa[V][:, mask], y[V]), "H": (Xa[H][:, mask], y[H])},
                                {"selector_scope": "T" if branch == CTRL else "T+V (dùng y_V)"})
        inter = selected[CTRL] & selected[CONT]
        union = selected[CTRL] | selected[CONT]
        diag.append({"scenario": "P6", "seed": seed, "jaccard": len(inter) / len(union),
                     "selected_control": sorted(selected[CTRL]),
                     "selected_contaminated": sorted(selected[CONT])})
    log(f"  P6: {time.perf_counter() - t0:.1f}s")
    return runner.frame(), diag
