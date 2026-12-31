#!/usr/bin/env python3
"""Reproducible EEG seizure detection and five-state classification pipeline."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data import LABEL_NAMES, SAMPLING_HZ, ensure_dataset, load_dataset, write_eda_files
from src.features import extract_features, feature_names
from src.models import StandardScaler, compute_metrics, fit_predict_model, make_stratified_folds
from src.visualize import (
    bar_chart_svg,
    confusion_matrix_svg,
    grouped_model_svg,
    waveform_grid_svg,
)

SEED = 2026
N_SPLITS = 5
MODEL_NAMES = [
    "GaussianNB",
    "LDA",
    "LinearSVM",
    "KNN7",
    "SoftmaxRegression",
]
TASKS = {
    "binary": {
        "labels": [0, 1],
        "display_labels": ["Non-seizure", "Seizure"],
        "target_fn": lambda y: (y == 1).astype(np.int64),
    },
    "five_class": {
        "labels": [0, 1, 2, 3, 4],
        "display_labels": ["Seizure", "Tumor", "Healthy", "Eyes open", "Eyes closed"],
        "target_fn": lambda y: (y - 1).astype(np.int64),
    },
}


def aggregate_fold_metrics(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    frame = pd.DataFrame(rows)
    result: Dict[str, Dict[str, float]] = {}
    for model_name, group in frame.groupby("model", sort=False):
        summary: Dict[str, float] = {}
        for metric in [
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "roc_auc",
            "sensitivity",
            "specificity",
        ]:
            if metric in group and group[metric].notna().any():
                summary[f"{metric}_mean"] = float(group[metric].mean())
                summary[f"{metric}_sd"] = float(group[metric].std(ddof=1))
        result[model_name] = summary
    return result


def run_experiment(
    task_name: str,
    features: np.ndarray,
    y_task: np.ndarray,
    labels: List[int],
    display_labels: List[str],
    results_dir: Path,
    figures_dir: Path,
) -> tuple[Dict, pd.DataFrame]:
    folds = make_stratified_folds(y_task, n_splits=N_SPLITS, seed=SEED)
    n_classes = len(labels)
    fold_rows: List[Dict] = []
    oof_predictions: Dict[str, np.ndarray] = {
        name: np.empty(len(y_task), dtype=np.int64) for name in MODEL_NAMES
    }
    oof_probabilities: Dict[str, np.ndarray] = {
        name: np.empty((len(y_task), n_classes), dtype=np.float64)
        for name in MODEL_NAMES
    }
    binary_signed_weights: List[np.ndarray] = []
    multiclass_abs_weights: List[np.ndarray] = []

    for fold in range(N_SPLITS):
        train_mask = folds != fold
        test_mask = folds == fold
        scaler = StandardScaler().fit(features[train_mask])
        x_train = scaler.transform(features[train_mask])
        x_test = scaler.transform(features[test_mask])
        y_train = y_task[train_mask]
        y_test = y_task[test_mask]

        for model_index, model_name in enumerate(MODEL_NAMES):
            predictions, probabilities, model = fit_predict_model(
                model_name,
                x_train,
                y_train,
                x_test,
                n_classes=n_classes,
                seed=SEED + fold * 10 + model_index,
            )
            oof_predictions[model_name][test_mask] = predictions
            oof_probabilities[model_name][test_mask] = probabilities
            metrics = compute_metrics(y_test, predictions, labels, probabilities)
            row = {
                "task": task_name,
                "model": model_name,
                "fold": fold,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "roc_auc": metrics.get("roc_auc", np.nan),
                "sensitivity": metrics.get("sensitivity", np.nan),
                "specificity": metrics.get("specificity", np.nan),
            }
            fold_rows.append(row)
            print(
                f"[{task_name}] fold {fold + 1}/{N_SPLITS} "
                f"{model_name:18s} acc={metrics['accuracy']:.4f} "
                f"macroF1={metrics['macro_f1']:.4f}"
            )

            if model_name == "SoftmaxRegression":
                coef = model.coef_[:-1]
                if n_classes == 2:
                    binary_signed_weights.append(coef[:, 1] - coef[:, 0])
                multiclass_abs_weights.append(np.mean(np.abs(coef), axis=1))

    fold_frame = pd.DataFrame(fold_rows)
    summary = aggregate_fold_metrics(fold_rows)
    best_model = max(
        MODEL_NAMES, key=lambda name: summary[name]["macro_f1_mean"]
    )
    best_predictions = oof_predictions[best_model]
    best_probabilities = oof_probabilities[best_model]
    best_oof_metrics = compute_metrics(
        y_task, best_predictions, labels, best_probabilities
    )

    experiment = {
        "task": task_name,
        "labels": labels,
        "display_labels": display_labels,
        "n_samples": int(len(y_task)),
        "class_counts": [int(np.sum(y_task == label)) for label in labels],
        "models": summary,
        "best_model": best_model,
        "best_oof_metrics": best_oof_metrics,
        "softmax_importance": {
            "signed_weight_mean": (
                np.mean(binary_signed_weights, axis=0).tolist()
                if binary_signed_weights
                else []
            ),
            "abs_weight_mean": np.mean(multiclass_abs_weights, axis=0).tolist(),
        },
    }

    # Saved predictions for complete out-of-fold reproducibility.
    prediction_frame = pd.DataFrame(
        {
            "row_index": np.arange(len(y_task)),
            "true_class": y_task,
            "predicted_class": best_predictions,
        }
    )
    for class_index, label in enumerate(labels):
        prediction_frame[f"prob_class_{label}"] = best_probabilities[:, class_index]
    prediction_frame.to_csv(results_dir / f"predictions_{task_name}.csv", index=False)

    confusion_matrix_svg(
        figures_dir / f"confusion_{task_name}.svg",
        best_oof_metrics["confusion_matrix"],
        display_labels,
        f"{task_name.replace('_', ' ').title()} Confusion Matrix — {best_model}",
        cell=80 if len(labels) == 2 else 96,
    )
    return experiment, fold_frame


def write_report_files(
    metrics: Dict,
    fold_frame: pd.DataFrame,
    results_dir: Path,
) -> None:
    fold_frame.to_csv(results_dir / "cv_results.csv", index=False)

    per_class_rows = []
    report_lines = [
        "Biomedical Signal Processing Course Project",
        "Epileptic Seizure Recognition — Out-of-Fold Evaluation",
        "=" * 72,
        "",
    ]
    for task_name, task in metrics["experiments"].items():
        task_metrics = task["best_oof_metrics"]
        report_lines.extend(
            [
                f"Task: {task_name}",
                f"Best model: {task['best_model']}",
                f"Accuracy: {task_metrics['accuracy']:.4f}",
                f"Macro F1: {task_metrics['macro_f1']:.4f}",
                f"Weighted F1: {task_metrics['weighted_f1']:.4f}",
                f"Balanced accuracy: {task_metrics['balanced_accuracy']:.4f}",
                f"ROC-AUC: {task_metrics.get('roc_auc', float('nan')):.4f}",
            ]
        )
        if task_name == "binary":
            report_lines.extend(
                [
                    f"Sensitivity: {task_metrics['sensitivity']:.4f}",
                    f"Specificity: {task_metrics['specificity']:.4f}",
                ]
            )
        report_lines.append("")
        for item, display_label in zip(
            task_metrics["per_class"], task["display_labels"]
        ):
            per_class_rows.append(
                {
                    "task": task_name,
                    "model": task["best_model"],
                    "class_label": item["label"],
                    "class_name": display_label,
                    "support": item["support"],
                    "precision": item["precision"],
                    "recall": item["recall"],
                    "f1": item["f1"],
                }
            )
            report_lines.append(
                f"  {display_label:12s} support={item['support']:4d} "
                f"precision={item['precision']:.4f} "
                f"recall={item['recall']:.4f} f1={item['f1']:.4f}"
            )
        report_lines.append("")

    pd.DataFrame(per_class_rows).to_csv(
        results_dir / "per_class_metrics.csv", index=False
    )
    (results_dir / "classification_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete EEG seizure recognition pipeline."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    start_time = time.time()
    np.random.seed(SEED)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = ensure_dataset(args.data_dir, allow_download=not args.no_download)
    raw_signals, labels, segment_ids, _ = load_dataset(csv_path)
    eda = write_eda_files(
        raw_signals, labels, segment_ids, csv_path, args.results_dir
    )
    print(
        f"Loaded {len(labels)} segments x {raw_signals.shape[1]} samples; "
        f"missing={eda['missing_values']}."
    )

    features = extract_features(raw_signals, SAMPLING_HZ)
    names = feature_names()
    if features.shape[1] != len(names):
        raise RuntimeError("Feature matrix dimension mismatch.")
    feature_summary = pd.DataFrame(
        {
            "feature": names,
            "mean": features.mean(axis=0),
            "std": features.std(axis=0),
            "min": features.min(axis=0),
            "max": features.max(axis=0),
        }
    )
    feature_summary.to_csv(args.results_dir / "feature_summary.csv", index=False)

    bar_chart_svg(
        args.figures_dir / "class_distribution.svg",
        [f"{label}: {LABEL_NAMES[label]}" for label in [1, 2, 3, 4, 5]],
        [int(np.sum(labels == label)) for label in [1, 2, 3, 4, 5]],
        "Class Distribution in Epileptic Seizure Recognition Dataset",
        "Number of 178-sample segments",
        color="#0F766E",
        value_fmt="{:.0f}",
    )
    waveform_grid_svg(
        args.figures_dir / "example_waveforms.svg",
        raw_signals,
        labels,
        LABEL_NAMES,
        SAMPLING_HZ,
    )

    experiments: Dict[str, Dict] = {}
    fold_frames = []
    for task_name, task in TASKS.items():
        y_task = task["target_fn"](labels)
        experiment, fold_frame = run_experiment(
            task_name,
            features,
            y_task,
            labels=task["labels"],
            display_labels=task["display_labels"],
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
        )
        experiments[task_name] = experiment
        fold_frames.append(fold_frame)

    all_fold_metrics = pd.concat(fold_frames, ignore_index=True)
    metrics = {
        "dataset": eda,
        "protocol": {
            "random_seed": SEED,
            "cross_validation": f"{N_SPLITS}-fold stratified",
            "scaler": "StandardScaler fitted on each training fold only",
            "feature_count": len(names),
            "models": MODEL_NAMES,
            "selection_metric": "mean macro-F1 across folds",
            "subject_identifier_available": False,
        },
        "feature_names": names,
        "experiments": experiments,
    }
    (args.results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report_files(metrics, all_fold_metrics, args.results_dir)

    binary_summary = experiments["binary"]["models"]
    multiclass_summary = experiments["five_class"]["models"]
    grouped_model_svg(
        args.figures_dir / "model_comparison.svg",
        MODEL_NAMES,
        [binary_summary[name]["macro_f1_mean"] for name in MODEL_NAMES],
        [multiclass_summary[name]["macro_f1_mean"] for name in MODEL_NAMES],
        "Five-Fold Mean Macro-F1 by Model",
    )

    importance = pd.DataFrame(
        {
            "feature": names,
            "binary_signed_weight_mean": experiments["binary"][
                "softmax_importance"
            ]["signed_weight_mean"],
            "five_class_mean_abs_weight": experiments["five_class"][
                "softmax_importance"
            ]["abs_weight_mean"],
        }
    )
    importance["binary_abs_weight"] = importance[
        "binary_signed_weight_mean"
    ].abs()
    importance.sort_values(
        "five_class_mean_abs_weight", ascending=False
    ).to_csv(args.results_dir / "feature_importance.csv", index=False)

    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - start_time, 2),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "n_rows": int(len(labels)),
        "n_raw_samples": int(raw_signals.shape[1]),
        "n_engineered_features": int(features.shape[1]),
        "models": MODEL_NAMES,
        "folds": N_SPLITS,
        "seed": SEED,
    }
    (args.results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("\nPipeline completed successfully.")
    print(f"Results: {args.results_dir.resolve()}")
    print(f"Figures: {args.figures_dir.resolve()}")
    print(f"Runtime: {manifest['runtime_seconds']} seconds")


if __name__ == "__main__":
    main()
