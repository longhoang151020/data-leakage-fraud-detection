"""Ba họ mô hình được khảo sát (cấu hình cố định, không tinh chỉnh siêu tham số)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def make_model(name: str, seed: int, class_weight="balanced"):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=seed)
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight=class_weight,
                                      random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                      class_weight=class_weight, n_jobs=-1, random_state=seed)
    # Biến thể "grown": không giới hạn độ sâu/lá — chỉ dùng cho phân tích khả năng ghi nhớ (D3)
    if name == "decision_tree_grown":
        return DecisionTreeClassifier(class_weight=class_weight, random_state=seed)
    if name == "random_forest_grown":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features="sqrt",
                                      class_weight=class_weight, n_jobs=-1, random_state=seed)
    raise ValueError(f"Không có mô hình: {name}")
