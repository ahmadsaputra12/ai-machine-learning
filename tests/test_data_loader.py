"""Tests for data loader utilities."""

import unittest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader


class TestDataLoader(unittest.TestCase):
    
    def test_load_iris(self):
        X, y = DataLoader.load_dataset('iris')
        self.assertEqual(X.shape[0], 150)
        self.assertEqual(X.shape[1], 4)
    
    def test_generate_classification(self):
        X, y = DataLoader.generate_classification(n_samples=200, n_features=10)
        self.assertEqual(X.shape, (200, 10))
    
    def test_generate_regression(self):
        X, y = DataLoader.generate_regression(n_samples=200, n_features=5)
        self.assertEqual(X.shape, (200, 5))
    
    def test_split_data(self):
        X, y = DataLoader.generate_classification(n_samples=100)
        X_train, X_test, y_train, y_test = DataLoader.split_data(X, y, test_size=0.2)
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)
    
    def test_scale(self):
        X, y = DataLoader.generate_classification(n_samples=100)
        X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
        X_train_s, X_test_s, scaler = DataLoader.scale(X_train, X_test)
        self.assertAlmostEqual(X_train_s.mean(), 0, places=1)
    
    def test_generate_moons(self):
        X, y = DataLoader.generate_nonlinear(n_samples=200, dataset='moons')
        self.assertEqual(X.shape, (200, 2))


if __name__ == '__main__':
    unittest.main()
