"""Dimensionality Reduction Algorithms."""

import numpy as np
from sklearn.decomposition import PCA, KernelPCA, TruncatedSVD, NMF, FastICA
from sklearn.manifold import TSNE, Isomap
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA


class DimReductionCollection:
    """Unified interface for dimensionality reduction."""
    
    @staticmethod
    def pca(X, n_components=2, random_state=42):
        model = PCA(n_components=n_components, random_state=random_state)
        X_reduced = model.fit_transform(X)
        return {'model': model, 'X_reduced': X_reduced, 'explained_variance': model.explained_variance_ratio_, 'cumulative_var': np.cumsum(model.explained_variance_ratio_)}
    
    @staticmethod
    def kernel_pca(X, n_components=2, kernel='rbf', random_state=42):
        model = KernelPCA(n_components=n_components, kernel=kernel, random_state=random_state)
        X_reduced = model.fit_transform(X)
        return {'model': model, 'X_reduced': X_reduced}
    
    @staticmethod
    def tsne(X, n_components=2, perplexity=30, random_state=42):
        model = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
        X_reduced = model.fit_transform(X)
        return {'model': model, 'X_reduced': X_reduced, 'kl_divergence': model.kl_divergence_}
    
    @staticmethod
    def lda(X, y, n_components=2):
        model = LDA(n_components=n_components)
        X_reduced = model.fit_transform(X, y)
        return {'model': model, 'X_reduced': X_reduced, 'explained_variance': model.explained_variance_ratio_}
    
    @staticmethod
    def ica(X, n_components=2, random_state=42):
        model = FastICA(n_components=n_components, random_state=random_state)
        X_reduced = model.fit_transform(X)
        return {'model': model, 'X_reduced': X_reduced}
    
    @staticmethod
    def svd(X, n_components=2, random_state=42):
        model = TruncatedSVD(n_components=n_components, random_state=random_state)
        X_reduced = model.fit_transform(X)
        return {'model': model, 'X_reduced': X_reduced, 'explained_variance': model.explained_variance_ratio_}
    
    @staticmethod
    def find_optimal_components(X, max_components=None, threshold=0.95):
        """Find number of components for given variance threshold."""
        max_comp = max_components or min(X.shape)
        pca = PCA(n_components=min(max_comp, min(X.shape) - 1))
        pca.fit(X)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        n_optimal = np.argmax(cumulative >= threshold) + 1
        return {'n_components': n_optimal, 'cumulative_variance': cumulative, 'threshold': threshold}
