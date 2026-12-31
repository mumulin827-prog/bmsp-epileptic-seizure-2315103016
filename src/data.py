"""Dataset acquisition, loading, and exploratory helpers."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "harunshimanto/epileptic-seizure-recognition"
)
ARCHIVE_NAME = "epileptic-seizure-recognition.zip"
CSV_NAME = "Epileptic Seizure Recognition.csv"
SAMPLING_HZ = 173.61
LABEL_NAMES = {
    1: "seizure",
    2: "tumor region",
    3: "healthy area",
    4: "eyes open",
    5: "eyes closed",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_dataset(data_dir: Path, allow_download: bool = True) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / CSV_NAME
    archive_path = data_dir / ARCHIVE_NAME
    if csv_path.exists():
        return csv_path
    if not allow_download:
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    if not archive_path.exists():
        request = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            archive_path.write_bytes(response.read())
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(data_dir)
    if not csv_path.exists():
        raise FileNotFoundError("Downloaded archive did not contain the expected CSV.")
    return csv_path


def load_dataset(
    csv_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    frame = pd.read_csv(csv_path)
    if frame.shape[1] != 180:
        raise ValueError(f"Expected 180 columns, found {frame.shape[1]}")
    segment_ids = frame.iloc[:, 0].astype(str).to_numpy()
    feature_frame = frame.iloc[:, 1:179]
    features = feature_frame.to_numpy(dtype=np.float64)
    labels = frame.iloc[:, -1].to_numpy(dtype=np.int64)
    if not np.isfinite(features).all():
        raise ValueError("Dataset contains non-finite feature values.")
    return features, labels, segment_ids, frame


def eda_summary(
    features: np.ndarray,
    labels: np.ndarray,
    segment_ids: np.ndarray,
    csv_path: Path,
) -> Dict:
    unique, counts = np.unique(labels, return_counts=True)
    duration = features.shape[1] / SAMPLING_HZ
    return {
        "source": DATASET_URL,
        "csv_sha256": sha256_file(csv_path),
        "n_segments": int(features.shape[0]),
        "n_samples_per_segment": int(features.shape[1]),
        "sampling_hz": SAMPLING_HZ,
        "segment_duration_s": round(duration, 4),
        "n_classes": int(len(unique)),
        "class_counts": {
            f"{int(k)}:{LABEL_NAMES.get(int(k), 'unknown')}": int(v)
            for k, v in zip(unique, counts)
        },
        "missing_values": int(np.isnan(features).sum()),
        "duplicate_feature_rows": int(
            len(features) - np.unique(features, axis=0).shape[0]
        ),
        "unique_segment_ids": int(len(np.unique(segment_ids))),
        "raw_mean": float(np.mean(features)),
        "raw_std": float(np.std(features)),
        "raw_min": float(np.min(features)),
        "raw_max": float(np.max(features)),
        "note": (
            "The Kaggle CSV does not provide a verified subject identifier. "
            "Evaluation therefore uses stratified segment-level splits; this "
            "limitation is reported explicitly."
        ),
    }


def write_eda_files(
    features: np.ndarray,
    labels: np.ndarray,
    segment_ids: np.ndarray,
    csv_path: Path,
    results_dir: Path,
) -> Dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = eda_summary(features, labels, segment_ids, csv_path)
    (results_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    seizure = (labels == 1).astype(float)
    means = features.mean(axis=0)
    stds = features.std(axis=0) + 1e-12
    d = (
        (features[seizure == 1].mean(axis=0) - features[seizure == 0].mean(axis=0))
        / np.sqrt(
            0.5
            * (
                features[seizure == 1].var(axis=0)
                + features[seizure == 0].var(axis=0)
                + 1e-12
            )
        )
    )
    discriminability = pd.DataFrame(
        {
            "sample_index": np.arange(1, features.shape[1] + 1),
            "mean": means,
            "std": stds,
            "cohens_d_seizure_vs_non": d,
            "abs_cohens_d": np.abs(d),
        }
    ).sort_values("abs_cohens_d", ascending=False)
    discriminability.to_csv(
        results_dir / "raw_sample_discriminability.csv", index=False
    )
    return summary
