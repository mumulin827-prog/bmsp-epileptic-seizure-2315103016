"""Interpretable time-domain, time-frequency, and spectral feature extraction."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

SAMPLING_HZ = 173.61
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def feature_names() -> List[str]:
    names = [
        "mean",
        "std",
        "min",
        "max",
        "median",
        "iqr",
        "range",
        "rms",
        "skewness",
        "kurtosis",
        "zero_crossing_rate",
        "line_length",
        "hjorth_activity",
        "hjorth_mobility",
        "hjorth_complexity",
    ]
    names += [f"q{i}_mean" for i in range(1, 5)]
    names += [f"q{i}_std" for i in range(1, 5)]
    names += [f"{band}_relative_power" for band in BANDS]
    names += [
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_entropy",
        "spectral_edge_95_hz",
    ]
    return names


def extract_features(raw: np.ndarray, sampling_hz: float = SAMPLING_HZ) -> np.ndarray:
    """Extract 32 features for each one-dimensional EEG segment."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("raw must be a 2-D array of shape (n_segments, n_samples)")

    eps = 1e-12
    mean = x.mean(axis=1)
    centered = x - mean[:, None]
    variance = np.mean(centered**2, axis=1)
    std = np.sqrt(variance + eps)
    minimum = x.min(axis=1)
    maximum = x.max(axis=1)
    median = np.median(x, axis=1)
    q25, q75 = np.percentile(x, [25, 75], axis=1)
    iqr = q75 - q25
    value_range = maximum - minimum
    rms = np.sqrt(np.mean(x**2, axis=1) + eps)
    skewness = np.mean(centered**3, axis=1) / (std**3 + eps)
    kurtosis = np.mean(centered**4, axis=1) / (std**4 + eps) - 3.0

    signs = np.sign(x)
    zero_crossing_rate = np.mean(
        signs[:, 1:] * signs[:, :-1] < 0, axis=1
    )
    first_diff = np.diff(x, axis=1)
    line_length = np.mean(np.abs(first_diff), axis=1)
    activity = variance
    diff_variance = np.var(first_diff, axis=1) + eps
    mobility = np.sqrt(diff_variance / (variance + eps))
    second_diff = np.diff(first_diff, axis=1)
    second_diff_variance = np.var(second_diff, axis=1) + eps
    mobility_diff = np.sqrt(second_diff_variance / diff_variance)
    complexity = mobility_diff / (mobility + eps)

    chunks = np.array_split(x, 4, axis=1)
    quarter_means = np.column_stack([chunk.mean(axis=1) for chunk in chunks])
    quarter_stds = np.column_stack([chunk.std(axis=1) for chunk in chunks])

    spectrum = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], d=1.0 / sampling_hz)
    analysis_mask = (freqs >= 0.5) & (freqs <= 45.0)
    analysis_freqs = freqs[analysis_mask]
    analysis_power = spectrum[:, analysis_mask]
    total_power = analysis_power.sum(axis=1) + eps

    band_features = []
    for low, high in BANDS.values():
        mask = (analysis_freqs >= low) & (analysis_freqs < high)
        band_features.append(analysis_power[:, mask].sum(axis=1) / total_power)
    band_features = np.column_stack(band_features)

    normalized_power = analysis_power / total_power[:, None]
    centroid = np.sum(normalized_power * analysis_freqs[None, :], axis=1)
    bandwidth = np.sqrt(
        np.sum(
            normalized_power
            * (analysis_freqs[None, :] - centroid[:, None]) ** 2,
            axis=1,
        )
    )
    entropy = -np.sum(
        normalized_power * np.log2(normalized_power + eps), axis=1
    ) / np.log2(len(analysis_freqs))
    cumulative = np.cumsum(normalized_power, axis=1)
    edge_indices = np.argmax(cumulative >= 0.95, axis=1)
    edge_95 = analysis_freqs[edge_indices]

    features = np.column_stack(
        [
            mean,
            std,
            minimum,
            maximum,
            median,
            iqr,
            value_range,
            rms,
            skewness,
            kurtosis,
            zero_crossing_rate,
            line_length,
            activity,
            mobility,
            complexity,
            quarter_means,
            quarter_stds,
            band_features,
            centroid,
            bandwidth,
            entropy,
            edge_95,
        ]
    )
    if features.shape[1] != len(feature_names()):
        raise RuntimeError("Feature count does not match feature_names().")
    return features
