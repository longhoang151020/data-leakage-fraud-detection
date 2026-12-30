"""Chạy toàn bộ thực nghiệm Data Leakage và ghi kết quả CSV.

Cách dùng:
    python run_experiments.py                        # cả 3 nhóm, 5 seeds (585 lần huấn luyện)
    python run_experiments.py --groups feature       # chỉ một nhóm
    python run_experiments.py --quick                # 1 seed, để kiểm tra nhanh

Kết quả cho mỗi nhóm nằm ở results/<nhóm>/:
    <nhóm>_results_raw.csv       một dòng / (kịch bản, mức, nhánh, mô hình, seed, tập đánh giá)
    <nhóm>_paired_deltas.csv     Δ_contam, Δ_sameV, Δ_clean, Optimism Gap theo (mô hình, seed)
    <nhóm>_summary.csv           trung bình ± SD qua các seed
    <nhóm>_diagnostics.json      chẩn đoán riêng của từng kịch bản
    run_metadata.json            mã băm dữ liệu, seed, tham số, phiên bản thư viện
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from src.config import settings as S
from src.data.loader import audit
from src.evaluation.overview import load_paired, overview
from src.evaluation.paired import compute_paired, summarise
from src.scenarios import duplicate_leakage, feature_leakage, preprocessing_leakage
from src.scenarios.common import build_context

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RUNNERS = {"preprocessing": preprocessing_leakage.run,
           "feature": feature_leakage.run,
           "duplicate": duplicate_leakage.run}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def run_group(name, ctx):
    out = S.RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{name}]")
    t0 = time.perf_counter()
    res, diag = RUNNERS[name](ctx)
    scen = S.GROUPS[name]
    models = S.MODELS + S.GROWN_MODELS if name == "duplicate" else S.MODELS
    paired = compute_paired(res, {k: S.CONTAM_EVAL[k] for k in scen},
                            {k: S.COMPARABLE_V[k] for k in scen}, models=models)
    summary = summarise(paired)
    res.to_csv(out / f"{name}_results_raw.csv", index=False)
    paired.to_csv(out / f"{name}_paired_deltas.csv", index=False)
    summary.to_csv(out / f"{name}_summary.csv", index=False)
    (out / f"{name}_diagnostics.json").write_text(
        json.dumps(diag, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    if name == "duplicate":
        duplicate_leakage.d3_subset_deltas(res).to_csv(out / "d3_subset_deltas.csv", index=False)
    n_fits = int(res.groupby(["scenario", "level", "branch", "model", "seed"]).ngroups)
    meta = {"dataset": "data/fraud_detection.csv", "dataset_sha256": S.DATASET_SHA256,
            "holdout_seed": S.HOLDOUT_SEED, "dev_seeds": ctx.seeds, "threshold": S.THRESHOLD,
            "scenarios": scen, "n_fits": n_fits, "seconds": round(time.perf_counter() - t0, 1),
            "params": {"smote_ratios": S.SMOTE_RATIOS, "smote_k": S.SMOTE_K, "select_k": S.SELECT_K,
                       "f2_levels": S.F2_LEVELS, "f3_coverages": S.F3_COVERAGES,
                       "f4_sets": S.F4_SETS, "d3_q": S.D3_Q},
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__}}
    try:
        import imblearn
        meta["versions"]["imblearn"] = imblearn.__version__
    except ImportError:
        pass
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False,
                                                      default=_json_default), encoding="utf-8")
    print(f"  -> {n_fits} lần huấn luyện, {meta['seconds']}s, lưu tại {out}")
    return n_fits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=list(RUNNERS), default=list(RUNNERS))
    ap.add_argument("--quick", action="store_true", help="chỉ chạy 1 seed để kiểm tra nhanh")
    args = ap.parse_args()

    ctx = build_context(S.SEEDS[:1] if args.quick else S.SEEDS)
    a = audit(ctx.df)
    print(f"Dữ liệu: {a['rows']} dòng, tỷ lệ gian lận {a['fraud_rate']:.4f}, {a['n_users']} người dùng, "
          f"{a['duplicate_transaction_ids']} mã giao dịch lặp ({a['exact_duplicate_pairs']} giống hệt, "
          f"{a['near_duplicate_pairs']} gần trùng)")
    print(f"DEV = {len(ctx.dev_idx)} dòng | CLEAN_HOLDOUT = {len(ctx.h_idx)} dòng "
          f"({ctx.y[ctx.h_idx].sum()} gian lận) | seeds = {ctx.seeds}")
    S.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"source_row_id": ctx.df["source_row_id"],
                  "split": np.where(np.isin(np.arange(len(ctx.df)), ctx.h_idx), "H", "DEV")}) \
        .to_csv(S.RESULTS_DIR / "split_manifest_holdout.csv", index=False)

    total = sum(run_group(g, ctx) for g in args.groups)
    S.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    paired = load_paired()
    overview(paired, "AP").to_csv(S.SUMMARY_DIR / "summary_overview_ap.csv", index=False)
    overview(paired, "ROC_AUC").to_csv(S.SUMMARY_DIR / "summary_overview_rocauc.csv", index=False)
    print(f"Xong: {total} lần huấn luyện. Bảng tổng hợp: {S.SUMMARY_DIR}")


if __name__ == "__main__":
    main()
