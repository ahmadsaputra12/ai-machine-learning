"""Tests for regression models."""

import unittest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.supervised.regression.models import RegressorCollection


class TestRegression(unittest.TestCase):
    
    def setUp(self):
        self.X, self.y = DataLoader.generate_regression(n_samples=500, n_features=5)
        self.X_train, self.X_test, self.y_train, self.y_test = DataLoader.split_data(self.X, self.y)
    
    def test_all_models_train_predict(self):
        for name in ['linear_regression', 'ridge', 'lasso', 'random_forest', 'decision_tree']:
            model = RegressorCollection.get_model(name)
            model.fit(self.X_train, self.y_train)
            preds = model.predict(self.X_test)
            self.assertEqual(len(preds), len(self.y_test))
    
    def test_compare_all(self):
        models_subset = ['linear_regression', 'ridge', 'random_forest']
        results = RegressorCollection.compare_all(
            self.X_train, self.X_test, self.y_train, self.y_test, models_subset
        )
        for name in models_subset:
            self.assertIn('r2', results[name])
            self.assertGreater(results[name]['r2'], 0.5)


if __name__ == '__main__':
    unittest.main()
