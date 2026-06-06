"""Clustering Algorithms Collection."""

import numpy as np
from sklearn.cluster import (KMeans, DBSCAN, AgglomerativeClustering, 
                              MiniBatchKMeans, MeanShift, SpectralClustering,
                              OPTICS, Birch)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt


class ClusteringCollection:
    """Unified interface for all clustering algorithms."""
    
    @staticmethod
    def kmeans(X, n_clusters=3, random_state=42):
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels, 'centers': model.cluster_centers_, 'inertia': model.inertia_}
    
    @staticmethod
    def dbscan(X, eps=0.5, min_samples=5):
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels, 'n_clusters': len(set(labels)) - (1 if -1 in labels else 0)}
    
    @staticmethod
    def hierarchical(X, n_clusters=3, linkage='ward'):
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels}
    
    @staticmethod
    def gaussian_mixture(X, n_components=3, random_state=42):
        model = GaussianMixture(n_components=n_components, random_state=random_state)
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels, 'bic': model.bic(X), 'aic': model.aic(X)}
    
    @staticmethod
    def optics(X, min_samples=5, xi=0.05):
        model = OPTICS(min_samples=min_samples, xi=xi)
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels}
    
    @staticmethod
    def mean_shift(X):
        model = MeanShift()
        labels = model.fit_predict(X)
        return {'model': model, 'labels': labels, 'centers': model.cluster_centers_}
    
    @staticmethod
    def evaluate(X, labels):
        """Evaluate clustering quality."""
        mask = np.array(labels) != -1
        n_clusters = len(set(labels[mask]))
        result = {'n_clusters': n_clusters}
        if n_clusters >= 2 and mask.sum() > n_clusters:
            result['silhouette'] = silhouette_score(X[mask], np.array(labels)[mask])
            result['calinski_harabasz'] = calinski_harabasz_score(X[mask], np.array(labels)[mask])
        return result
    
    @staticmethod
    def elbow_method(X, max_k=10):
        """Find optimal K using elbow method."""
        inertias = []
        silhouettes = []
        K_range = range(2, max_k + 1)
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X, labels))
        return {'k_values': list(K_range), 'inertias': inertias, 'silhouettes': silhouettes, 
                'best_k': list(K_range)[np.argmax(silhouettes)]}
