"""Biểu đồ kết quả (lưu PNG, 300 DPI)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config.settings import FIG_DIR, GROWN_MODELS, MODEL_COLORS, MODEL_LABELS, MODELS  # noqa: E402


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
        "axes.edgecolor": "#cccccc", "axes.labelcolor": "#191919", "axes.titlecolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
        "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 8, "legend.frameon": False,
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, fname):
    fig.savefig(FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)
    return FIG_DIR / fname


def delta_plot(paired, metric, col, order, labels, title, fname, models=MODELS, note=None):
    """Mỗi hàng là một (kịch bản, mức); mỗi mô hình một chấm (trung bình ± SD) và các chấm mờ từng seed."""
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(order) + 1.6))
    d = paired[paired.metric == metric]
    offs = dict(zip(models, np.linspace(-0.22, 0.22, len(models))))
    for i, sl in enumerate(order):
        for m in models:
            g = d[(d.scenario == sl[0]) & (d.level == sl[1]) & (d.model == m)][col].dropna()
            if g.empty:
                continue
            yy = i + offs[m]
            ax.scatter(g, np.full(len(g), yy), s=14, color=MODEL_COLORS[m], alpha=0.35, linewidths=0)
            ax.errorbar(g.mean(), yy, xerr=g.std(ddof=1), fmt="o", color=MODEL_COLORS[m], ms=8,
                        elinewidth=2, capsize=0, mec="white", mew=1.5,
                        label=MODEL_LABELS[m] if i == 0 else None)
    ax.axvline(0, color="#666666", lw=1)
    ax.set_yticks(range(len(order)), [labels[s] for s in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Δ {metric}")
    ax.set_title(title, loc="left", pad=28)
    ax.legend(loc="lower left", ncols=len(models), bbox_to_anchor=(0, 1.0), fontsize=9, handletextpad=0.3)
    fig.text(0.01, 0.005, note or "Chấm lớn = trung bình 5 seeds, thanh ngang = ±1 SD, chấm mờ = từng seed.",
             fontsize=8, color="#666666")
    plt.tight_layout()
    return _save(fig, fname)


def optimism_plot(paired, order, labels, title, fname, baseline, metric="AP", models=MODELS):
    """Mỗi panel: Control@V → Contam@eval → Contam@H, mỗi mô hình một đường."""
    fig, axes = plt.subplots(1, len(order), figsize=(3.05 * len(order), 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    stages, lbl = ["control_V", "contam_eval", "contam_H"], ["Control\n@V", "Contam.\n@eval", "Contam.\n@H"]
    d = paired[paired.metric == metric]
    for ax, sl in zip(axes, order):
        for m in models:
            g = d[(d.scenario == sl[0]) & (d.level == sl[1]) & (d.model == m)][stages].mean()
            ax.plot(range(3), g.values, "-o", color=MODEL_COLORS[m], mec="white", mew=1.5, label=MODEL_LABELS[m])
        ax.axhline(baseline, color="#666666", ls="--", lw=1, label="Mốc ngẫu nhiên (tỷ lệ gian lận)")
        ax.set_xticks(range(3), lbl, fontsize=8.5)
        ax.set_title(labels[sl], loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"{metric} (trung bình 5 seeds)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left")
    plt.tight_layout()
    return _save(fig, fname)


def dose_response_f3(paired, baseline, fname="f3_dose_response_ap.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    d = paired[(paired.scenario == "F3") & (paired.metric == "AP")].copy()
    d["cov"] = d.level.str.extract(r"(\d+)").astype(int)[0]
    for ax, col, ttl in [(axes[0], "contam_eval", "AP báo cáo (contaminated @V)"),
                         (axes[1], "contam_H", "AP triển khai (contaminated @H)")]:
        for m in MODELS:
            g = d[d.model == m].groupby("cov")[col].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt="-o", color=MODEL_COLORS[m], mec="white",
                        mew=1.5, capsize=0, elinewidth=1.5, label=MODEL_LABELS[m])
        ax.axhline(baseline, color="#666666", ls="--", lw=1, label="Mốc ngẫu nhiên")
        ax.set_xticks([10, 30, 50, 80]); ax.set_xlabel("Độ phủ thanh tra (%)")
        ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Average Precision (trung bình ± SD, 5 seeds)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("F3 — Post-event feature: điểm báo cáo tăng theo độ phủ, điểm triển khai không đổi",
                 x=0.01, ha="left")
    plt.tight_layout()
    return _save(fig, fname)


def dose_response_d3(d3, fname="d3_dose_response_ap.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    qs = sorted(d3.level.str.extract(r"(\d+)").astype(int)[0].unique())
    for ax, e, ttl in [(axes[0], "V_leaked", "Trên các dòng V đã bị chép vào tập huấn luyện"),
                       (axes[1], "V", "Trên toàn bộ V (điểm sẽ được báo cáo)")]:
        for m in MODELS + GROWN_MODELS:
            g = d3[(d3.eval_set == e) & (d3.model == m)].copy()
            if g.empty:
                continue
            g["q"] = g.level.str.extract(r"(\d+)").astype(int)[0]
            g = g.groupby("q")["ΔAP"].agg(["mean", "std"]).reindex(qs)
            ls = "--" if m in GROWN_MODELS else "-"
            ax.errorbar(qs, g["mean"], yerr=g["std"], fmt="o", ls=ls, color=MODEL_COLORS[m], mec="white",
                        mew=1.5, elinewidth=1.5, label=MODEL_LABELS[m])
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xticks(qs); ax.set_xlabel("q — % dòng V bị chép vào tập huấn luyện")
        ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Δ AP: contaminated − control (trung bình ± SD)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("D3 — Khả năng ghi nhớ quyết định độ lớn của Duplicate Leakage", x=0.01, ha="left")
    plt.tight_layout()
    return _save(fig, fname)


def selection_frequency(p6_diag, feature_names, n_seeds, fname="p6_selection_frequency.png"):
    import pandas as pd
    freq = pd.DataFrame({b: [sum(f in s for s in p6_diag[f"selected_{b}"]) for f in feature_names]
                         for b in ["control", "contaminated"]}, index=feature_names)
    freq = freq[freq.sum(axis=1) > 0].sort_values(["contaminated", "control"], ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(freq) + 1.2))
    cmap = mpl.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#1757ac"])
    ax.imshow(freq.values, cmap=cmap, vmin=0, vmax=n_seeds, aspect="auto")
    for (i, j), v in np.ndenumerate(freq.values):
        ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v >= 3 else "#191919")
    ax.set_xticks([0, 1], ["Control (y_T)", "Contaminated (y_T ∪ y_V)"])
    ax.set_yticks(range(len(freq)), freq.index, fontsize=8)
    ax.grid(False)
    ax.set_title(f"P6: số seed (trên {n_seeds}) mà đặc trưng được chọn", loc="left", fontsize=10)
    plt.tight_layout()
    return _save(fig, fname)


def reported_vs_true(paired, baseline, fname="summary_reported_vs_true_ap.png"):
    d = paired[paired.metric == "AP"].groupby(["scenario", "level", "model"])[["contam_eval", "contam_H"]] \
        .mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for m in MODELS:
        g = d[d.model == m]
        ax.scatter(g.contam_eval, g.contam_H, s=55, color=MODEL_COLORS[m], edgecolor="white", linewidth=1.5,
                   label=MODEL_LABELS[m], zorder=3)
    ax.plot([0, 1], [0, 1], color="#666666", lw=1, ls=":", label="Điểm báo cáo = điểm thật")
    ax.axhline(baseline, color="#666666", lw=1, ls="--", label="Mốc ngẫu nhiên")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel("AP báo cáo khi có leakage (contaminated @eval)")
    ax.set_ylabel("AP thật trên clean holdout H")
    ax.set_title(f"Điểm báo cáo không phản ánh hiệu năng thật ({len(d)} tổ hợp kịch bản × mô hình)",
                 loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    return _save(fig, fname)


def sensitivity_heatmap(paired, order, labels, fname="summary_model_sensitivity_rocauc.png"):
    h = paired[paired.metric == "ROC_AUC"].groupby(["scenario", "level", "model"])["delta_contam"].mean() \
        .unstack("model")
    h = h.loc[order, MODELS]
    fig, ax = plt.subplots(figsize=(6.2, 0.36 * len(h) + 1.3))
    cmap = mpl.colors.LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#84b9f3", "#1757ac", "#0e3d7e"])
    vmax = float(np.nanmax(h.values))
    ax.imshow(np.clip(h.values, 0, None), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(h.values):
        ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.55 * vmax else "#191919")
    ax.set_xticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
    ax.set_yticks(range(len(h)), [labels[k] for k in order], fontsize=8.5)
    ax.xaxis.tick_top(); ax.grid(False)
    ax.set_title("Δ_contam ROC-AUC theo kịch bản × mô hình (giá trị âm hiển thị như 0)", loc="left",
                 fontsize=10, pad=24)
    plt.tight_layout()
    return _save(fig, fname)
