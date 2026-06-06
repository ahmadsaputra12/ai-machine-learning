"""Clustering Demo - K-Means elbow + DBSCAN."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.unsupervised.clustering.models import ClusteringCollection


def main():
    print("=" * 60)
    print("  CLUSTERING DEMO")
    print("=" * 60)
    
    X, y = DataLoader.generate_clustering(n_samples=500, n_clusters=4)
    print(f"\nDataset: {X.shape[0]} samples, true K=4\n")
    
    # Elbow method
    elbow = ClusteringCollection.elbow_method(X, max_k=8)
    print(f"Elbow Method - Best K: {elbow['best_k']}")
    for k, s in zip(elbow['k_values'], elbow['silhouettes']):
        print(f"  K={k}: Silhouette={s:.4f}")
    
    # K-Means
    print(f"\nK-Means (K=4):")
    result = ClusteringCollection.kmeans(X, n_clusters=4)
    metrics = ClusteringCollection.evaluate(X, result['labels'])
    print(f"  Silhouette: {metrics.get('silhouette', 'N/A'):.4f}")
    
    # DBSCAN
    print(f"\nDBSCAN:")
    result = ClusteringCollection.dbscan(X, eps=1.5, min_samples=5)
    print(f"  Clusters: {result['n_clusters']}")
    metrics = ClusteringCollection.evaluate(X, result['labels'])
    print(f"  Silhouette: {metrics.get('silhouette', 'N/A'):.4f}")


if __name__ == '__main__':
    main()
