"""Small deterministic smoke tests for the BMSP project."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.features import extract_features, feature_names
from src.models import LinearSVM, StandardScaler, binary_roc_auc, compute_metrics, softmax

ROOT = Path(__file__).resolve().parents[1]


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_finiteness(self):
        rng = np.random.default_rng(7)
        raw = rng.normal(size=(8, 178))
        features = extract_features(raw)
        self.assertEqual(features.shape, (8, len(feature_names())))
        self.assertTrue(np.isfinite(features).all())

    def test_standard_scaler_uses_training_statistics(self):
        train = np.array([[0.0, 2.0], [2.0, 4.0]])
        test = np.array([[4.0, 6.0]])
        scaler = StandardScaler().fit(train)
        transformed = scaler.transform(test)
        np.testing.assert_allclose(transformed, [[3.0, 3.0]], atol=1e-12)


class ModelUtilityTests(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0])

    def test_perfect_metrics(self):
        truth = np.array([0, 0, 1, 1])
        pred = np.array([0, 0, 1, 1])
        probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        metrics = compute_metrics(truth, pred, [0, 1], probs)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_roc_auc_ranking(self):
        truth = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(binary_roc_auc(truth, scores), 1.0)

    def test_linear_svm_separates_two_gaussian_clusters(self):
        rng = np.random.default_rng(11)
        x = np.vstack(
            [rng.normal(-1.5, 0.35, size=(40, 3)), rng.normal(1.5, 0.35, size=(40, 3))]
        )
        y = np.array([0] * 40 + [1] * 40)
        model = LinearSVM(epochs=250, seed=11).fit(x, y, n_classes=2)
        self.assertGreater(np.mean(model.predict(x) == y), 0.95)

    def test_dataset_is_available_when_packaged_locally(self):
        csv_path = ROOT / "data" / "Epileptic Seizure Recognition.csv"
        if not csv_path.exists():
            self.skipTest("Dataset not downloaded in this checkout.")
        self.assertGreater(csv_path.stat().st_size, 1_000_000)


if __name__ == "__main__":
    unittest.main()
