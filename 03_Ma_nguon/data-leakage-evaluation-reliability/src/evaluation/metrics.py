"""Chỉ số đánh giá và bộ chạy huấn luyện–chấm điểm."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.config.settings import METRICS, THRESHOLD
from src.models.classifiers import make_model


def evaluate(scores, y_true, threshold: float = THRESHOLD) -> dict:
    """AP, ROC-AUC, F1, Precision, Recall và ma trận nhầm lẫn.

    Nếu tập đánh giá chỉ có một lớp, chỉ số không xác định được ghi là NaN (không gán 0/1).
    """
    y_true = np.asarray(y_true)
    pred = (scores >= threshold).astype(int)
    out = {"n": len(y_true), "n_pos": int(y_true.sum()), "prevalence": float(y_true.mean()),
           "pred_pos_rate": float(pred.mean()), "mean_score": float(np.mean(scores))}
    if len(np.unique(y_true)) < 2:
        out.update({m: np.nan for m in METRICS})
    else:
        out.update({"AP": average_precision_score(y_true, scores),
                    "ROC_AUC": roc_auc_score(y_true, scores),
                    "F1": f1_score(y_true, pred, zero_division=0),
                    "Precision": precision_score(y_true, pred, zero_division=0),
                    "Recall": recall_score(y_true, pred, zero_division=0)})
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out.update({"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
    return out


class Runner:
    """Huấn luyện một mô hình và chấm điểm trên nhiều tập; mỗi tập đánh giá ghi một dòng kết quả."""

    def __init__(self):
        self.results: list[dict] = []
        self.scores: dict = {}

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

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)
