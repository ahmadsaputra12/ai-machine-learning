"""Tests for evaluation metrics."""

import unittest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.evaluation import ModelEvaluator


class TestEvaluation(unittest.TestCase):
    
    def test_classification_metrics(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        metrics = ModelEvaluator.classification_metrics(y_true, y_pred)
        self.assertIn('accuracy', metrics)
        self.assertIn('f1', metrics)
        self.assertGreater(metrics['accuracy'], 0.5)
    
    def test_regression_metrics(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.8, 4.1, 4.9])
        metrics = ModelEvaluator.regression_metrics(y_true, y_pred)
        self.assertIn('r2', metrics)
        self.assertIn('rmse', metrics)
        self.assertGreater(metrics['r2'], 0.9)
    
    def test_clustering_metrics(self):
        X = np.random.randn(100, 2)
        labels = np.random.randint(0, 3, 100)
        metrics = ModelEvaluator.clustering_metrics(X, labels)
        self.assertIn('silhouette', metrics)


if __name__ == '__main__':
    unittest.main()
