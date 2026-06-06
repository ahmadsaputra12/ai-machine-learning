"""Tests for classification models."""

import unittest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.supervised.classification.models import ClassifierCollection


class TestClassification(unittest.TestCase):
    
    def setUp(self):
        self.X, self.y = DataLoader.load_dataset('iris')
        self.X_train, self.X_test, self.y_train, self.y_test = DataLoader.split_data(self.X, self.y)
    
    def test_all_models_train_predict(self):
        for name in ['decision_tree', 'random_forest', 'logistic_regression', 'knn', 'naive_bayes']:
            model = ClassifierCollection.get_model(name)
            model.fit(self.X_train, self.y_train)
            preds = model.predict(self.X_test)
            self.assertEqual(len(preds), len(self.y_test))
    
    def test_compare_all(self):
        models_subset = ['decision_tree', 'random_forest', 'logistic_regression']
        results = ClassifierCollection.compare_all(
            self.X_train, self.X_test, self.y_train, self.y_test, models_subset
        )
        for name in models_subset:
            self.assertIn(name, results)
            self.assertIn('accuracy', results[name])
            self.assertGreater(results[name]['accuracy'], 0.5)
    
    def test_ensemble(self):
        ensemble = ClassifierCollection.create_ensemble(['random_forest', 'gradient_boosting'])
        ensemble.fit(self.X_train, self.y_train)
        preds = ensemble.predict(self.X_test)
        self.assertEqual(len(preds), len(self.y_test))
    
    def test_cross_validate(self):
        results = ClassifierCollection.cross_validate_all(self.X, self.y)
        self.assertIn('random_forest', results)
        self.assertIn('mean', results['random_forest'])


if __name__ == '__main__':
    unittest.main()
