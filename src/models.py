"""NumPy-only models, metrics, and cross-validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


class StandardScaler:
    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxRegression:
    learning_rate: float = 0.03
    epochs: int = 550
    l2: float = 1e-3
    seed: int = 42

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "SoftmaxRegression":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = x.shape
        z = np.column_stack([x, np.ones(n)])
        targets = np.eye(n_classes)[y]
        rng = np.random.default_rng(self.seed)
        self.coef_ = rng.normal(0.0, 0.01, size=(d + 1, n_classes))
        m = np.zeros_like(self.coef_)
        v = np.zeros_like(self.coef_)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.epochs + 1):
            probs = softmax(z @ self.coef_)
            grad = z.T @ (probs - targets) / n
            grad[:-1] += self.l2 * self.coef_[:-1]
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            self.coef_ -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = np.column_stack([x, np.ones(len(x))])
        return softmax(z @ self.coef_)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


@dataclass
class LinearSVM:
    """One-vs-rest linear support vector machine with squared hinge loss."""

    learning_rate: float = 0.025
    epochs: int = 500
    l2: float = 1e-3
    seed: int = 42

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "LinearSVM":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = x.shape
        z = np.column_stack([x, np.ones(n)])
        signs = 2.0 * np.eye(n_classes)[y] - 1.0
        rng = np.random.default_rng(self.seed)
        self.coef_ = rng.normal(0.0, 0.01, size=(d + 1, n_classes))
        m = np.zeros_like(self.coef_)
        v = np.zeros_like(self.coef_)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.epochs + 1):
            scores = z @ self.coef_
            active = (1.0 - signs * scores) > 0.0
            grad = -(z.T @ (signs * active)) / n
            grad[:-1] += self.l2 * self.coef_[:-1]
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            self.coef_ -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        z = np.column_stack([x, np.ones(len(x))])
        return z @ self.coef_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        # A tempered softmax converts one-vs-rest margins into ranking scores.
        return softmax(2.0 * self.decision_function(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.decision_function(x).argmax(axis=1)


@dataclass
class GaussianNaiveBayes:
    var_smoothing: float = 1e-3

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        self.classes_ = np.unique(y)
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        self.means_ = np.vstack([x[y == c].mean(axis=0) for c in self.classes_])
        global_var = x.var(axis=0)
        epsilon = self.var_smoothing * max(global_var.max(), 1.0)
        self.vars_ = np.vstack(
            [x[y == c].var(axis=0) + epsilon for c in self.classes_]
        )
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        log_probs = []
        for prior, mean, var in zip(self.priors_, self.means_, self.vars_):
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * var) + (x - mean) ** 2 / var, axis=1
            )
            log_probs.append(np.log(prior) + log_likelihood)
        stacked = np.column_stack(log_probs)
        return softmax(stacked)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


@dataclass
class LinearDiscriminantAnalysis:
    regularization: float = 1e-3

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LinearDiscriminantAnalysis":
        self.classes_ = np.unique(y)
        n, d = x.shape
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        self.means_ = np.vstack([x[y == c].mean(axis=0) for c in self.classes_])
        scatter = np.zeros((d, d))
        for c, mean in zip(self.classes_, self.means_):
            centered = x[y == c] - mean
            scatter += centered.T @ centered
        covariance = scatter / max(n - len(self.classes_), 1)
        covariance += self.regularization * np.eye(d)
        self.precision_ = np.linalg.pinv(covariance)
        self.weights_ = self.means_ @ self.precision_
        self.intercepts_ = (
            -0.5 * np.sum(self.weights_ * self.means_, axis=1)
            + np.log(self.priors_)
        )
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights_.T + self.intercepts_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.decision_function(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.decision_function(x).argmax(axis=1)]


@dataclass
class KNearestNeighbors:
    n_neighbors: int = 7
    chunk_size: int = 256

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNearestNeighbors":
        self.x_ = np.asarray(x, dtype=np.float32)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        self.x_norm_ = np.sum(self.x_ * self.x_, axis=1)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        result = np.zeros((n, len(self.classes_)), dtype=np.float64)
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            batch = x[start:stop]
            distances = (
                np.sum(batch * batch, axis=1)[:, None]
                + self.x_norm_[None, :]
                - 2.0 * (batch @ self.x_.T)
            )
            idx = np.argpartition(
                distances, self.n_neighbors, axis=1
            )[:, : self.n_neighbors]
            neighbor_labels = self.y_[idx]
            for row in range(len(batch)):
                counts = np.bincount(neighbor_labels[row], minlength=len(self.classes_))
                result[start + row] = counts / self.n_neighbors
        return result

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


def make_stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    folds = np.empty(len(y), dtype=np.int64)
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[index] = position % n_splits
    return folds


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]
) -> np.ndarray:
    lookup = {label: idx for idx, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[lookup[int(truth)], lookup[int(pred)]] += 1
    return matrix


def binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = y_true == 1
    n_pos = int(positives.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    rank = 1.0
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = 0.5 * (rank + rank + (j - i) - 1)
        ranks[order[i:j]] = average_rank
        rank += j - i
        i = j
    positive_rank_sum = ranks[positives].sum()
    return float(
        (positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[int],
    probabilities: np.ndarray | None = None,
) -> Dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels)
    support = matrix.sum(axis=1)

    per_class = []
    for class_index, label in enumerate(labels):
        true_positive = matrix[class_index, class_index]
        false_positive = matrix[:, class_index].sum() - true_positive
        false_negative = matrix[class_index, :].sum() - true_positive
        precision = true_positive / (true_positive + false_positive + 1e-12)
        recall = true_positive / (true_positive + false_negative + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        per_class.append(
            {
                "label": int(label),
                "support": int(support[class_index]),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )

    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(np.mean([item["f1"] for item in per_class]))
    weighted_f1 = float(
        np.average(
            [item["f1"] for item in per_class],
            weights=[item["support"] for item in per_class],
        )
    )
    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": float(np.mean([p["precision"] for p in per_class])),
        "macro_recall": float(np.mean([p["recall"] for p in per_class])),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }

    if len(labels) == 2:
        tn, fp = matrix[0, 0], matrix[0, 1]
        metrics["sensitivity"] = float(matrix[1, 1] / (matrix[1, 1] + matrix[1, 0] + 1e-12))
        metrics["specificity"] = float(tn / (tn + fp + 1e-12))
        metrics["balanced_accuracy"] = 0.5 * (
            metrics["sensitivity"] + metrics["specificity"]
        )
        if probabilities is not None:
            metrics["roc_auc"] = binary_roc_auc(
                y_true.astype(np.int64), probabilities[:, 1]
            )
    else:
        metrics["balanced_accuracy"] = metrics["macro_recall"]
        if probabilities is not None:
            aucs = []
            for index, label in enumerate(labels):
                aucs.append(
                    binary_roc_auc((y_true == label).astype(np.int64), probabilities[:, index])
                )
            metrics["roc_auc"] = float(np.nanmean(aucs))
    return metrics


def fit_predict_model(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_classes: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, object]:
    if model_name == "SoftmaxRegression":
        model = SoftmaxRegression(seed=seed).fit(x_train, y_train, n_classes)
    elif model_name == "LinearSVM":
        model = LinearSVM(seed=seed).fit(x_train, y_train, n_classes)
    elif model_name == "GaussianNB":
        model = GaussianNaiveBayes().fit(x_train, y_train)
    elif model_name == "LDA":
        model = LinearDiscriminantAnalysis().fit(x_train, y_train)
    elif model_name == "KNN7":
        model = KNearestNeighbors(n_neighbors=7).fit(x_train, y_train)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    probabilities = model.predict_proba(x_test)
    predictions = probabilities.argmax(axis=1)
    return predictions, probabilities, model
