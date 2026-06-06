"""Tests for clustering models."""

import unittest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.unsupervised.clustering.models import ClusteringCollection


class TestClustering(unittest.TestCase):
    
    def setUp(self):
        self.X, self.y = DataLoader.generate_clustering(n_samples=300, n_clusters=4)
    
    def test_kmeans(self):
        result = ClusteringCollection.kmeans(self.X, n_clusters=4)
        self.assertEqual(len(result['labels']), len(self.X))
        self.assertIn('centers', result)
    
    def test_dbscan(self):
        result = ClusteringCollection.dbscan(self.X, eps=1.0, min_samples=5)
        self.assertEqual(len(result['labels']), len(self.X))
    
    def test_hierarchical(self):
        result = ClusteringCollection.hierarchical(self.X, n_clusters=4)
        self.assertEqual(len(result['labels']), len(self.X))
    
    def test_elbow_method(self):
        result = ClusteringCollection.elbow_method(self.X, max_k=6)
        self.assertIn('best_k', result)
        self.assertGreaterEqual(result['best_k'], 2)
    
    def test_evaluate(self):
        result = ClusteringCollection.kmeans(self.X, n_clusters=4)
        metrics = ClusteringCollection.evaluate(self.X, result['labels'])
        self.assertIn('silhouette', metrics)
        self.assertGreater(metrics['silhouette'], 0)


if __name__ == '__main__':
    unittest.main()
