"""Các đại lượng so sánh ghép cặp giữa CONTROL_VALID và CONTAMINATED_EVAL.

Với cùng (mô hình, hạt giống):
- delta_contam  = M(contam, V*) − M(control, V)     : mức "lạm phát điểm số" (Delta Contam)
- delta_sameV   = M(contam, V)  − M(control, V)     : so trên cùng V thật
- delta_clean   = M(contam, H)  − M(control, H)     : thay đổi hiệu năng thật trên CLEAN_HOLDOUT
- optimism_gap  = M(contam, V*) − M(contam, H)      : Optimism Gap
V* là tập đánh giá bị nhiễm mà người mắc lỗi sẽ báo cáo (thường là V; với P3 là V_contam).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config.settings import CONTAMINATED_EVAL, CONTROL_VALID, METRICS


def _control_level(ctrl_levels, level):
    if level in ctrl_levels:
        return level
    base = level.split(" | ")[0]
    if base in ctrl_levels:
        return base
    return "-"


def compute_paired(res: pd.DataFrame, contam_eval: dict, comparable_v: dict, models=None) -> pd.DataFrame:
    out = []
    for scen, ev in contam_eval.items():
        r = res[res.scenario == scen]
        if r.empty:
            continue
        if models is not None:
            r = r[r.model.isin(models)]
        ctrl, cont = r[r.branch == CONTROL_VALID], r[r.branch == CONTAMINATED_EVAL]
        ctrl_levels = set(ctrl.level)
        for level in cont.level.unique():
            k = ctrl[ctrl.level == _control_level(ctrl_levels, level)]
            c = cont[cont.level == level]

            def piv(d, e):
                return d[d.eval_set == e].set_index(["model", "seed"])[METRICS]

            cV, cH = piv(k, "V"), piv(k, "H")
            tE, tV, tH = piv(c, ev), piv(c, "V"), piv(c, "H")
            for m in METRICS:
                d = pd.DataFrame({"control_V": cV[m], "contam_eval": tE[m],
                                  "contam_V": tV[m] if comparable_v[scen] else np.nan,
                                  "control_H": cH[m], "contam_H": tH[m]})
                d["metric"], d["scenario"], d["level"] = m, scen, level
                out.append(d.reset_index())
    p = pd.concat(out, ignore_index=True)
    p["delta_contam"] = p["contam_eval"] - p["control_V"]
    p["delta_sameV"] = p["contam_V"] - p["control_V"]
    p["delta_clean"] = p["contam_H"] - p["control_H"]
    p["optimism_gap"] = p["contam_eval"] - p["contam_H"]
    p["control_gap"] = p["control_V"] - p["control_H"]
    return p[["scenario", "level", "model", "seed", "metric", "control_V", "contam_eval", "contam_V",
              "control_H", "contam_H", "delta_contam", "delta_sameV", "delta_clean", "optimism_gap",
              "control_gap"]]


def summarise(paired: pd.DataFrame) -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn qua các hạt giống, kèm số hạt giống có delta_contam > 0."""
    cols = ["control_V", "contam_eval", "control_H", "contam_H",
            "delta_contam", "delta_sameV", "delta_clean", "optimism_gap"]
    g = paired.groupby(["scenario", "level", "model", "metric"], sort=False)
    s = g[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in s.columns]
    s["n_seeds_delta_contam_pos"] = g["delta_contam"].apply(lambda x: int((x > 0).sum()))
    s["n_seeds"] = g.size()
    return s.reset_index()
