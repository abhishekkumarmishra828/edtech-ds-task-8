from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "ensemble_model_summary.json"
COMPARISON_CSV_PATH = OUTPUT_DIR / "accuracy_comparison_report.csv"
COMPARISON_TXT_PATH = OUTPUT_DIR / "accuracy_comparison_report.txt"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
FEATURE_IMPORTANCE_SVG_PATH = OUTPUT_DIR / "feature_importance.svg"
PREDICTIONS_PATH = OUTPUT_DIR / "random_forest_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "task8_random_forest_report.txt"

FEATURE_COLUMNS = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
]
TARGET_COLUMN = "diagnosis_binary"


def gini_impurity(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(1 - np.sum(probabilities**2))


def majority_class(y: np.ndarray) -> int:
    values, counts = np.unique(y, return_counts=True)
    return int(values[np.argmax(counts)])


def best_split(
    x: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    min_samples_leaf: int,
) -> tuple[int | None, float | None, float]:
    base_gini = gini_impurity(y)
    best_feature = None
    best_threshold = None
    best_gain = 0.0

    for feature_index in feature_indices:
        values = np.unique(x[:, feature_index])
        if len(values) <= 1:
            continue
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            left_mask = x[:, feature_index] <= threshold
            right_mask = ~left_mask
            if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
                continue
            left_gini = gini_impurity(y[left_mask])
            right_gini = gini_impurity(y[right_mask])
            weighted_gini = (left_mask.sum() / len(y)) * left_gini + (right_mask.sum() / len(y)) * right_gini
            gain = base_gini - weighted_gini
            if gain > best_gain:
                best_gain = float(gain)
                best_feature = int(feature_index)
                best_threshold = float(threshold)

    return best_feature, best_threshold, best_gain


def build_tree(
    x: np.ndarray,
    y: np.ndarray,
    depth: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int | None,
    rng: np.random.Generator,
) -> dict:
    node = {
        "samples": int(len(y)),
        "gini": round(gini_impurity(y), 4),
        "benign_count": int((y == 0).sum()),
        "malignant_count": int((y == 1).sum()),
        "predicted_class": int(majority_class(y)),
    }

    if depth >= max_depth or len(y) < min_samples_split or gini_impurity(y) == 0:
        node["type"] = "leaf"
        return node

    all_features = np.arange(x.shape[1])
    if max_features is None or max_features >= x.shape[1]:
        candidate_features = all_features
    else:
        candidate_features = rng.choice(all_features, size=max_features, replace=False)

    feature_index, threshold, gain = best_split(x, y, candidate_features, min_samples_leaf)
    if feature_index is None or threshold is None or gain <= 0:
        node["type"] = "leaf"
        return node

    left_mask = x[:, feature_index] <= threshold
    right_mask = ~left_mask

    node.update(
        {
            "type": "decision",
            "feature": FEATURE_COLUMNS[feature_index],
            "threshold": round(threshold, 4),
            "information_gain": round(gain, 6),
            "left": build_tree(x[left_mask], y[left_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf, max_features, rng),
            "right": build_tree(x[right_mask], y[right_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf, max_features, rng),
        }
    )
    return node


def predict_one(row: np.ndarray, tree: dict) -> int:
    node = tree
    while node["type"] != "leaf":
        feature_index = FEATURE_COLUMNS.index(node["feature"])
        if row[feature_index] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return int(node["predicted_class"])


def predict_tree(x: np.ndarray, tree: dict) -> np.ndarray:
    return np.array([predict_one(row, tree) for row in x], dtype=int)


def train_test_split_manual(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_count = int(round(len(shuffled) * test_size))
    return shuffled.iloc[test_count:].copy(), shuffled.iloc[:test_count].copy()


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1
    return (train_x - mean) / std, (test_x - mean) / std, mean, std


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_trees: int,
    max_depth: int,
    max_features: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(random_state)
    trees = []
    tree_predictions = []

    for tree_index in range(n_trees):
        bootstrap_indices = rng.integers(0, len(x_train), size=len(x_train))
        bootstrap_x = x_train[bootstrap_indices]
        bootstrap_y = y_train[bootstrap_indices]
        tree = build_tree(
            bootstrap_x,
            bootstrap_y,
            depth=0,
            max_depth=max_depth,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features=max_features,
            rng=rng,
        )
        trees.append(tree)
        tree_predictions.append(predict_tree(x_test, tree))

    prediction_matrix = np.vstack(tree_predictions)
    majority_predictions = []
    malignant_probabilities = []
    for column in prediction_matrix.T:
        counts = Counter(column)
        majority_predictions.append(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0])
        malignant_probabilities.append(float((column == 1).mean()))

    return np.array(majority_predictions, dtype=int), np.array(malignant_probabilities), trees


def collect_feature_importance(tree: dict, importance: dict[str, float]) -> None:
    if tree["type"] == "leaf":
        return
    importance[tree["feature"]] += float(tree["information_gain"]) * int(tree["samples"])
    collect_feature_importance(tree["left"], importance)
    collect_feature_importance(tree["right"], importance)


def feature_importance_dataframe(trees: list[dict]) -> pd.DataFrame:
    importance = defaultdict(float)
    for tree in trees:
        collect_feature_importance(tree, importance)
    total = sum(importance.values()) or 1.0
    rows = [
        {"feature": feature, "importance": importance[feature] / total}
        for feature in FEATURE_COLUMNS
    ]
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def create_feature_importance_svg(importance_df: pd.DataFrame) -> None:
    width, height = 900, 520
    left, top = 210, 70
    bar_height = 34
    gap = 18
    max_width = 560
    max_value = importance_df["importance"].max() or 1

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="450" y="35" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">Random Forest Feature Importance</text>',
    ]

    for i, row in enumerate(importance_df.itertuples(index=False)):
        y = top + i * (bar_height + gap)
        bar_width = max_width * (row.importance / max_value)
        elements.append(f'<text x="{left - 12}" y="{y + 23}" text-anchor="end" font-family="Arial" font-size="14">{row.feature}</text>')
        elements.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" fill="#4dabf7"/>')
        elements.append(f'<text x="{left + bar_width + 10:.1f}" y="{y + 23}" font-family="Arial" font-size="14">{row.importance:.3f}</text>')

    elements.append("</svg>")
    FEATURE_IMPORTANCE_SVG_PATH.write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df[TARGET_COLUMN] = df["diagnosis"].map({"B": 0, "M": 1})
    missing_values = df.isnull().sum()
    class_distribution = df["diagnosis"].value_counts().sort_index()
    train_df, test_df = train_test_split_manual(df, test_size=0.2, random_state=42)

    x_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    x_train, x_test, mean, std = standardize(x_train_raw, x_test_raw)

    decision_tree = build_tree(
        x_train,
        y_train,
        depth=0,
        max_depth=4,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=None,
        rng=np.random.default_rng(42),
    )
    decision_tree_predictions = predict_tree(x_test, decision_tree)
    decision_tree_metrics = classification_metrics(y_test, decision_tree_predictions)

    n_trees = 25
    max_features = int(np.sqrt(len(FEATURE_COLUMNS)))
    forest_predictions, forest_probabilities, forest_trees = train_random_forest(
        x_train,
        y_train,
        x_test,
        n_trees=n_trees,
        max_depth=4,
        max_features=max_features,
        random_state=42,
    )
    forest_metrics = classification_metrics(y_test, forest_predictions)

    comparison_df = pd.DataFrame(
        [
            {"model": "Decision Tree", **decision_tree_metrics},
            {"model": "Random Forest", **forest_metrics},
        ]
    )
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    importance_df = feature_importance_dataframe(forest_trees)
    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    create_feature_importance_svg(importance_df)

    predictions_df = test_df[["patient_id", "diagnosis", *FEATURE_COLUMNS]].copy()
    predictions_df["actual_class"] = np.where(y_test == 1, "malignant", "benign")
    predictions_df["random_forest_predicted_class"] = np.where(forest_predictions == 1, "malignant", "benign")
    predictions_df["malignant_vote_probability"] = np.round(forest_probabilities, 4)
    predictions_df["correct_prediction"] = y_test == forest_predictions
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    comparison_text = "\n".join(
        [
            "Accuracy Comparison Report",
            "=" * 58,
            comparison_df[["model", "accuracy", "precision", "recall", "f1_score"]].to_string(index=False),
        ]
    )
    COMPARISON_TXT_PATH.write_text(comparison_text, encoding="utf-8")

    model_summary = {
        "algorithm": "Manual Random Forest",
        "dataset": "Breast Cancer",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_trees": n_trees,
        "max_depth": 4,
        "max_features_per_split": max_features,
        "feature_scaling": {
            "mean": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, mean)},
            "std": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, std)},
        },
        "decision_tree_metrics": decision_tree_metrics,
        "random_forest_metrics": forest_metrics,
        "feature_importance": importance_df.to_dict(orient="records"),
        "trees": forest_trees,
    }
    MODEL_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 8")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Random Forest using Breast Cancer Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append("")
    lines.append("2. Features And Target")
    lines.append(f"Features: {', '.join(FEATURE_COLUMNS)}")
    lines.append("Target: diagnosis_binary where benign = 0 and malignant = 1")
    lines.append("")
    lines.append("3. Missing Values")
    lines.append(missing_values.to_string())
    lines.append("")
    lines.append("4. Class Distribution")
    lines.append(class_distribution.to_string())
    lines.append("")
    lines.append("5. Ensemble Model")
    lines.append(f"Random Forest trees: {n_trees}")
    lines.append("Each tree used bootstrap samples.")
    lines.append(f"Features considered per split: {max_features}")
    lines.append("")
    lines.append("6. Random Forest vs Decision Tree")
    lines.append(comparison_df[["model", "accuracy", "precision", "recall", "f1_score"]].to_string(index=False))
    lines.append("")
    lines.append("7. Feature Importance")
    lines.append(importance_df.to_string(index=False))
    lines.append("")
    lines.append("8. Interpretation")
    lines.append("- Random Forest combines many decision trees using bagging.")
    lines.append("- Each tree sees a bootstrap sample, which reduces variance.")
    lines.append("- At each split, only a subset of features is considered, making trees less correlated.")
    lines.append("- Feature importance shows which measurements helped most in classification.")
    lines.append("")
    lines.append("9. Output Files")
    lines.append("outputs/ensemble_model_summary.json")
    lines.append("outputs/accuracy_comparison_report.csv")
    lines.append("outputs/accuracy_comparison_report.txt")
    lines.append("outputs/feature_importance.csv")
    lines.append("outputs/feature_importance.svg")
    lines.append("outputs/random_forest_predictions.csv")
    lines.append("outputs/task8_random_forest_report.txt")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Comparison report saved to: {COMPARISON_CSV_PATH}")
    print(f"Feature importance saved to: {FEATURE_IMPORTANCE_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
