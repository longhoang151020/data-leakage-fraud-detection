"""Bảng tổng hợp 21 cấu hình rò rỉ (đọc từ results/<nhóm>/*_paired_deltas.csv)."""
from __future__ import annotations

import pandas as pd

from src.config.settings import MODEL_LABELS, MODELS, RESULTS_DIR

GROUP_NAME = {"P": "Preprocessing", "F": "Feature", "D": "Duplicate / User", "U": "Duplicate / User"}
ORDER = [("P1", "-"), ("P2", "-"), ("P3", "1:10"), ("P3", "1:1"), ("P6", "k=10"),
         ("F2", "sens=0.3, fpr=0.1"), ("F2", "sens=0.6, fpr=0.05"), ("F2", "sens=0.9, fpr=0.01"),
         ("F3", "coverage=10%"), ("F3", "coverage=30%"), ("F3", "coverage=50%"), ("F3", "coverage=80%"),
         ("F4", "low-card | V-label"), ("F4", "low-card | naive"), ("F4", "high-card | V-label"),
         ("F4", "high-card | naive"), ("D1", "-"), ("U1", "-"), ("D3", "q=5%"), ("D3", "q=10%"), ("D3", "q=20%")]
SHORT = {"P1": "P1 Scaler", "P2": "P2 Imputation", "P3": "P3 SMOTE", "P6": "P6 Feature sel.",
         "F2": "F2 Noisy target", "F3": "F3 Post-event", "F4": "F4 Target enc.", "D1": "D1 Duplicate",
         "U1": "U1 User-level", "D3": "D3 Dup. ratio"}
LABELS = {k: SHORT[k[0]] + ("" if k[1] == "-" else f" ({k[1]})") for k in ORDER}


def load_paired(groups=("preprocessing", "feature", "duplicate"), main_models_only=True) -> pd.DataFrame:
    frames = [pd.read_csv(RESULTS_DIR / g / f"{g}_paired_deltas.csv") for g in groups
              if (RESULTS_DIR / g / f"{g}_paired_deltas.csv").exists()]
    p = pd.concat(frames, ignore_index=True)
    if main_models_only:
        p = p[p.model.isin(MODELS)]
    return p


def overview(paired: pd.DataFrame, metric: str) -> pd.DataFrame:
    d = paired[paired.metric == metric]
    g = d.groupby(["scenario", "level", "model"])[["delta_contam", "delta_clean", "optimism_gap"]].mean()
    cons = d.groupby(["scenario", "level", "model"])["delta_contam"].apply(lambda x: int((x > 0).sum()))
    rows = []
    for k in [k for k in ORDER if k in set(map(tuple, d[["scenario", "level"]].drop_duplicates().values))]:
        r = {"Nhóm": GROUP_NAME[k[0][0]], "Kịch bản": LABELS[k]}
        for m in MODELS:
            r[f"Δ_contam {MODEL_LABELS[m].split()[0][:3]}"] = g.loc[(*k, m), "delta_contam"]
        r["Δ_clean (max |·|)"] = g.loc[k, "delta_clean"].abs().max()
        r["Gap max"] = g.loc[k, "optimism_gap"].max()
        r["seed Δ>0 (min)"] = f"{cons.loc[k].min()}/5"
        rows.append(r)
    return pd.DataFrame(rows)
