"""Sinh toàn bộ biểu đồ từ results/ (chạy sau run_experiments.py).

    python plot_results.py
Biểu đồ được lưu tại results/figures/ (PNG, 300 DPI).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import settings as S
from src.evaluation.overview import LABELS, ORDER, load_paired
from src.visualization import plots as P


def main():
    P.setup_style()
    manifest = pd.read_csv(S.RESULTS_DIR / "split_manifest_holdout.csv")
    y = pd.read_csv(S.DATA_PATH, usecols=[S.TARGET])[S.TARGET].to_numpy()
    baseline = float(y[manifest.split.to_numpy() == "H"].mean())      # mốc ngẫu nhiên = tỷ lệ gian lận của H
    made = []

    # ---------------- Preprocessing
    f = S.RESULTS_DIR / "preprocessing" / "preprocessing_paired_deltas.csv"
    if f.exists():
        p = pd.read_csv(f)
        order = [k for k in ORDER if k[0].startswith("P")]
        made.append(P.delta_plot(p, "AP", "delta_contam", order, LABELS,
                                 "Δ_contam (AP): điểm contaminated − điểm control", "p_delta_contam_ap.png"))
        made.append(P.delta_plot(p, "AP", "delta_clean", order, LABELS,
                                 "Δ_clean (AP): contaminated − control trên clean holdout H", "p_delta_clean_ap.png"))
        made.append(P.optimism_plot(p, order, LABELS, "Điểm AP báo cáo khi có leakage so với hiệu năng trên H",
                                    "p_optimism_ap.png", baseline))
        diag = pd.DataFrame(json.loads((S.RESULTS_DIR / "preprocessing" / "preprocessing_diagnostics.json")
                                       .read_text(encoding="utf-8")))
        p6 = diag[diag.scenario == "P6"]
        feats = sorted(set().union(*p6.selected_control, *p6.selected_contaminated),
                       key=lambda s: (not any(s == c for c in S.NUM_COLS), s))
        made.append(P.selection_frequency(p6, feats, len(p6)))

    # ---------------- Feature
    f = S.RESULTS_DIR / "feature" / "feature_paired_deltas.csv"
    if f.exists():
        p = pd.read_csv(f)
        order = [k for k in ORDER if k[0].startswith("F")]
        made.append(P.delta_plot(p, "AP", "delta_contam", order, LABELS,
                                 "Δ_contam (AP): điểm contaminated − control trên cùng V", "f_delta_contam_ap.png"))
        made.append(P.delta_plot(p, "AP", "optimism_gap", order, LABELS,
                                 "Optimism Gap (AP): điểm báo cáo trên V − điểm thật trên H",
                                 "f_optimism_gap_ap.png"))
        made.append(P.dose_response_f3(p, baseline))
        sel = [("F2", "sens=0.6, fpr=0.05"), ("F3", "coverage=50%"), ("F4", "high-card | V-label"),
               ("F4", "high-card | naive")]
        made.append(P.optimism_plot(p, sel, LABELS, "Điểm AP báo cáo khi có Feature Leakage so với hiệu năng thật",
                                    "f_optimism_ap.png", baseline))

    # ---------------- Duplicate / User
    f = S.RESULTS_DIR / "duplicate" / "duplicate_paired_deltas.csv"
    if f.exists():
        p = pd.read_csv(f)
        order = [k for k in ORDER if k[0] in ("D1", "U1", "D3")]
        allm = S.MODELS + S.GROWN_MODELS
        made.append(P.delta_plot(p, "AP", "delta_contam", order, LABELS,
                                 "Δ_contam (AP): contaminated − control trên V", "d_delta_contam_ap.png",
                                 models=allm,
                                 note="D1/U1: hai V khác nhau → chỉ mô tả. D3: cùng V → ghép cặp. "
                                      "Chấm lớn = trung bình, thanh = ±1 SD, chấm mờ = từng seed."))
        made.append(P.delta_plot(p, "AP", "delta_clean", order, LABELS,
                                 "Δ_clean (AP): contaminated − control trên clean holdout H",
                                 "d_delta_clean_ap.png", models=allm))
        made.append(P.dose_response_d3(pd.read_csv(S.RESULTS_DIR / "duplicate" / "d3_subset_deltas.csv")))

    # ---------------- Tổng hợp
    paired = load_paired()
    present = set(map(tuple, paired[["scenario", "level"]].drop_duplicates().values))
    order = [k for k in ORDER if k in present]
    if order:
        made.append(P.delta_plot(paired, "AP", "delta_contam", order, LABELS,
                                 "Δ_contam (AP) — mọi kịch bản leakage, 3 mô hình", "summary_delta_contam_ap.png"))
        made.append(P.delta_plot(paired, "ROC_AUC", "delta_contam", order, LABELS,
                                 "Δ_contam (ROC-AUC) — mọi kịch bản leakage, 3 mô hình",
                                 "summary_delta_contam_rocauc.png"))
        made.append(P.delta_plot(paired, "AP", "delta_clean", order, LABELS,
                                 "Δ_clean (AP): leakage không mang lại lợi ích thật trên H",
                                 "summary_delta_clean_ap.png"))
        made.append(P.reported_vs_true(paired, baseline))
        made.append(P.sensitivity_heatmap(paired, order, LABELS))
        d = paired[paired.metric == "AP"].groupby(["scenario", "level", "model"]).delta_clean.mean()
        print(f"Δ_clean AP nằm trong [{d.min():+.4f}, {d.max():+.4f}] cho {len(d)} tổ hợp kịch bản × mô hình.")
    for m in made:
        print("đã lưu", m.relative_to(S.ROOT))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
