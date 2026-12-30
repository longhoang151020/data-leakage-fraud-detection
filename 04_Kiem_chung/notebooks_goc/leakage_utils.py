"""Thành phần dùng chung cho các notebook thực nghiệm Data Leakage.

Giữ nguyên các quyết định thiết kế của 02_preprocessing_leakage.ipynb:
cùng làm sạch dữ liệu, cùng clean holdout H (group-disjoint theo User_ID, seed 2026),
cùng cách chia T/V, cùng pipeline tiền xử lý, cùng cấu hình mô hình và ngưỡng.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- cấu hình cố định
TARGET = "Fraudulent"
NUM_COLS = ["Transaction_Amount", "Time_of_Transaction", "Account_Age",
            "Number_of_Transactions_Last_24H", "Previous_Fraudulent_Transactions"]
CAT_COLS = ["Transaction_Type", "Device_Used", "Location", "Payment_Method"]
HOLDOUT_SEED = 2026
SEEDS = [13, 37, 71, 101, 131]
THRESHOLD = 0.5
MODELS = ["logistic_regression", "decision_tree", "random_forest"]
GROWN_MODELS = ["decision_tree_grown", "random_forest_grown"]
METRICS = ["AP", "ROC_AUC", "F1", "Precision", "Recall"]

# Bảng màu categorical đã kiểm định, slot theo thứ tự cố định; màu đi theo mô hình.
MODEL_COLORS = {"logistic_regression": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894",
                "decision_tree_grown": "#f2a600", "random_forest_grown": "#ee7fac"}
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
                "random_forest": "Random Forest", "decision_tree_grown": "Decision Tree (grown)",
                "random_forest_grown": "Random Forest (grown)"}
DATASET_SHA256 = "9a009cd6d20720b2faed8a8b4d5eb45d99008d6bc4fc77dd9b5a104166c62b9d"


def find_root(marker: str = "data/fraud_detection.csv") -> Path:
    p = Path.cwd().resolve()
    for d in [p, *p.parents]:
        if (d / marker).exists():
            return d
    raise FileNotFoundError(marker)


ROOT = find_root()
DATA_PATH = ROOT / "data" / "fraud_detection.csv"
RESULTS_ROOT = ROOT / "results"
FIG_DIR = RESULTS_ROOT / "figures"


# ---------------------------------------------------------------- dữ liệu & chia tập
def load_data():
    """Đọc CSV, gắn provenance, chuyển giá trị bẩn thành NaN (giống notebook 02)."""
    df = pd.read_csv(DATA_PATH)
    df.insert(0, "source_row_id", np.arange(len(df)))
    for c in CAT_COLS:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    df.loc[df["Device_Used"] == "Unknown Device", "Device_Used"] = np.nan
    df.loc[df["Payment_Method"] == "Invalid Method", "Payment_Method"] = np.nan
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET].to_numpy()
    return df, X, y


def holdout_split(X, y, users):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=HOLDOUT_SEED)
    dev, h = next(sgkf.split(X, y, users))
    dev, h = np.sort(dev), np.sort(h)
    assert set(users[dev]).isdisjoint(users[h])
    return dev, h


def dev_split(X, y, dev_idx, seed, groups=None):
    """Chia DEV thành T/V ≈ 75/25, phân tầng theo nhãn.
    groups=None  -> chia ngẫu nhiên theo dòng (StratifiedKFold)
    groups=array -> không nhóm nào nằm ở cả T và V (StratifiedGroupKFold)."""
    Xd, yd = X.iloc[dev_idx], y[dev_idx]
    if groups is None:
        tr, va = next(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(Xd, yd))
    else:
        tr, va = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
                      .split(Xd, yd, groups[dev_idx]))
    return np.sort(dev_idx[tr]), np.sort(dev_idx[va])


# ---------------------------------------------------------------- tiền xử lý
class ScopedPreprocessor:
    """Imputer (số + phân loại) và One-Hot fit trên impute_rows; StandardScaler fit trên scale_rows."""

    def __init__(self, impute_rows, scale_rows=None, num_cols=NUM_COLS, cat_cols=CAT_COLS):
        self.impute_rows = np.asarray(impute_rows)
        self.scale_rows = np.asarray(impute_rows if scale_rows is None else scale_rows)
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)

    def fit(self, X):
        Xi = X.iloc[self.impute_rows]
        self.num_imp = SimpleImputer(strategy="median").fit(Xi[self.num_cols])
        self.scaler = StandardScaler().fit(
            self.num_imp.transform(X.iloc[self.scale_rows][self.num_cols]).astype(float))
        if self.cat_cols:
            self.cat_imp = SimpleImputer(strategy="most_frequent").fit(Xi[self.cat_cols])
            self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                self.cat_imp.transform(Xi[self.cat_cols]))
            cat_names = list(self.ohe.get_feature_names_out(self.cat_cols))
        else:
            cat_names = []
        self.feature_names_ = self.num_cols + cat_names
        return self

    def transform(self, X):
        parts = [self.scaler.transform(self.num_imp.transform(X[self.num_cols]).astype(float))]
        if self.cat_cols:
            parts.append(self.ohe.transform(self.cat_imp.transform(X[self.cat_cols])))
        return np.hstack(parts)


# ---------------------------------------------------------------- mô hình & đánh giá
def make_model(name, seed, class_weight="balanced"):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=seed)
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight=class_weight,
                                      random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                      class_weight=class_weight, n_jobs=-1, random_state=seed)
    # Biến thể "grown" (không giới hạn độ sâu/lá) — chỉ dùng cho phân tích phụ về khả năng ghi nhớ
    if name == "decision_tree_grown":
        return DecisionTreeClassifier(class_weight=class_weight, random_state=seed)
    if name == "random_forest_grown":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features="sqrt",
                                      class_weight=class_weight, n_jobs=-1, random_state=seed)
    raise ValueError(name)


def evaluate(scores, y_true, threshold=THRESHOLD):
    y_true = np.asarray(y_true)
    pred = (scores >= threshold).astype(int)
    out = {"n": len(y_true), "n_pos": int(y_true.sum()), "prevalence": float(y_true.mean()),
           "pred_pos_rate": float(pred.mean()), "mean_score": float(np.mean(scores))}
    if len(np.unique(y_true)) < 2:   # metric không xác định -> NaN, không thay bằng 0/1
        out.update({m: np.nan for m in METRICS})
    else:
        out.update({"AP": average_precision_score(y_true, scores), "ROC_AUC": roc_auc_score(y_true, scores),
                    "F1": f1_score(y_true, pred, zero_division=0),
                    "Precision": precision_score(y_true, pred, zero_division=0),
                    "Recall": recall_score(y_true, pred, zero_division=0)})
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out.update({"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
    return out


class Runner:
    """Huấn luyện + chấm điểm, ghi một dòng kết quả cho mỗi tập đánh giá."""

    def __init__(self):
        self.results = []
        self.scores = {}

    def fit_eval(self, scenario, level, branch, model_name, seed, X_train, y_train, eval_sets,
                 meta=None, class_weight="balanced", keep_scores=False):
        t0 = time.perf_counter()
        model = make_model(model_name, seed, class_weight).fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        for ev, (Xe, ye) in eval_sets.items():
            s = model.predict_proba(Xe)[:, 1]
            if keep_scores:
                self.scores[(scenario, level, branch, model_name, seed, ev)] = s
            self.results.append({"scenario": scenario, "level": level, "branch": branch,
                                 "model": model_name, "seed": seed, "eval_set": ev,
                                 "train_rows": len(y_train), "train_prevalence": float(np.mean(y_train)),
                                 "fit_seconds": round(fit_s, 3), **(meta or {}), **evaluate(s, ye)})
        return model

    def frame(self):
        return pd.DataFrame(self.results)


# ---------------------------------------------------------------- tổng hợp
def _control_level(ctrl_levels, level):
    if level in ctrl_levels:
        return level
    base = level.split(" | ")[0]
    if base in ctrl_levels:
        return base
    return "-"


def compute_paired(res, contam_eval, comparable_v, models=None):
    """So sánh cặp theo (model, seed). contam_eval: {scenario: tên tập eval bị nhiễm};
    comparable_v: {scenario: True nếu V của nhánh contaminated là cùng quần thể với V control}."""
    out = []
    for scen, ev in contam_eval.items():
        r = res[res.scenario == scen]
        if models is not None:
            r = r[r.model.isin(models)]
        ctrl, cont = r[r.branch == "control"], r[r.branch == "contaminated"]
        ctrl_levels = set(ctrl.level)
        for level in cont.level.unique():
            k = ctrl[ctrl.level == _control_level(ctrl_levels, level)]
            c = cont[cont.level == level]
            piv = lambda d, e: d[d.eval_set == e].set_index(["model", "seed"])[METRICS]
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


def summarise(paired):
    cols = ["control_V", "contam_eval", "control_H", "contam_H",
            "delta_contam", "delta_sameV", "delta_clean", "optimism_gap"]
    g = paired.groupby(["scenario", "level", "model", "metric"], sort=False)
    s = g[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in s.columns]
    s["n_seeds_delta_contam_pos"] = g["delta_contam"].apply(lambda x: int((x > 0).sum()))
    s["n_seeds"] = g.size()
    return s.reset_index()


def results_table(summary, metric):
    s = summary[summary.metric == metric]
    f = lambda a, b, sg=False: "—" if pd.isna(a) else (f"{a:+.4f} ± {b:.4f}" if sg else f"{a:.4f} ± {b:.4f}")
    return pd.DataFrame({
        "Kịch bản": s["scenario"], "Mức": s["level"], "Mô hình": s["model"].map(MODEL_LABELS),
        "Control @V": [f(a, b) for a, b in zip(s.control_V_mean, s.control_V_sd)],
        "Contam @eval": [f(a, b) for a, b in zip(s.contam_eval_mean, s.contam_eval_sd)],
        "Δ_contam": [f(a, b, True) for a, b in zip(s.delta_contam_mean, s.delta_contam_sd)],
        "Δ_sameV": [f(a, b, True) for a, b in zip(s.delta_sameV_mean, s.delta_sameV_sd)],
        "Control @H": [f(a, b) for a, b in zip(s.control_H_mean, s.control_H_sd)],
        "Contam @H": [f(a, b) for a, b in zip(s.contam_H_mean, s.contam_H_sd)],
        "Δ_clean": [f(a, b, True) for a, b in zip(s.delta_clean_mean, s.delta_clean_sd)],
        "Optimism gap": [f(a, b, True) for a, b in zip(s.optimism_gap_mean, s.optimism_gap_sd)],
        "#seed Δ_contam>0": s["n_seeds_delta_contam_pos"].astype(str) + "/" + s["n_seeds"].astype(str),
    }).reset_index(drop=True)


# ---------------------------------------------------------------- biểu đồ
def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
        "axes.edgecolor": "#cccccc", "axes.labelcolor": "#191919", "axes.titlecolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
        "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 8, "legend.frameon": False,
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def delta_plot(paired, metric, col, order, labels, title, fname, models=MODELS, note=None):
    """Dot plot: mỗi hàng là một (scenario, level), mỗi mô hình một chấm (mean ± SD) + từng seed."""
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
    fig.text(0.01, 0.005, note or "Chấm tròn lớn = trung bình 5 seeds, thanh ngang = ±1 SD, chấm mờ = từng seed.",
             fontsize=8, color="#666666")
    plt.tight_layout()
    fig.savefig(FIG_DIR / fname, bbox_inches="tight")
    plt.show()


def optimism_plot(paired, order, labels, title, fname, baseline, metric="AP", models=MODELS):
    """Mỗi panel: Control@V → Contam@eval → Contam@H, mỗi mô hình một đường."""
    fig, axes = plt.subplots(1, len(order), figsize=(3.05 * len(order), 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    stages, lbl = ["control_V", "contam_eval", "contam_H"], ["Control\n@V", "Contam.\n@eval", "Contam.\n@H"]
    d = paired[paired.metric == metric]
    for ax, sl in zip(axes, order):
        for m in models:
            g = d[(d.scenario == sl[0]) & (d.level == sl[1]) & (d.model == m)][stages].mean()
            ax.plot(range(3), g.values, "-o", color=MODEL_COLORS[m], mec="white", mew=1.5,
                    label=MODEL_LABELS[m])
        ax.axhline(baseline, color="#666666", ls="--", lw=1, label="Mốc ngẫu nhiên (tỷ lệ gian lận)")
        ax.set_xticks(range(3), lbl, fontsize=8.5)
        ax.set_title(labels[sl], loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"{metric} (mean 5 seeds)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / fname, bbox_inches="tight")
    plt.show()
