"""Data Loading & Preprocessing Utilities."""

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer, load_digits,
    load_diabetes, load_boston,
    make_classification, make_regression, make_blobs, make_moons, make_circles,
    fetch_20newsgroups, fetch_california_housing
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer


class DataLoader:
    """Centralized data loading and preprocessing."""
    
    CLASSIFICATION_DATASETS = ['iris', 'wine', 'breast_cancer', 'digits']
    REGRESSION_DATASETS = ['diabetes', 'california_housing']
    
    @staticmethod
    def load_dataset(name='iris'):
        """Load a built-in sklearn dataset."""
        loaders = {
            'iris': load_iris,
            'wine': load_wine,
            'breast_cancer': load_breast_cancer,
            'digits': load_digits,
            'diabetes': load_diabetes,
            'california_housing': fetch_california_housing,
        }
        if name not in loaders:
            raise ValueError(f"Dataset '{name}' not found. Available: {list(loaders.keys())}")
        data = loaders[name]()
        return pd.DataFrame(data.data, columns=data.feature_names if hasattr(data, 'feature_names') else [f"f{i}" for i in range(data.data.shape[1])]), pd.Series(data.target, name='target')
    
    @staticmethod
    def generate_classification(n_samples=1000, n_features=20, n_classes=2, n_informative=None):
        """Generate synthetic classification data."""
        n_inf = n_informative or max(2, n_features // 2)
        X, y = make_classification(n_samples=n_samples, n_features=n_features, n_classes=n_classes, n_informative=n_inf, random_state=42)
        cols = [f'feature_{i}' for i in range(n_features)]
        return pd.DataFrame(X, columns=cols), pd.Series(y, name='target')
    
    @staticmethod
    def generate_regression(n_samples=1000, n_features=10, noise=10):
        """Generate synthetic regression data."""
        X, y = make_regression(n_samples=n_samples, n_features=n_features, noise=noise, random_state=42)
        cols = [f'feature_{i}' for i in range(n_features)]
        return pd.DataFrame(X, columns=cols), pd.Series(y, name='target')
    
    @staticmethod
    def generate_clustering(n_samples=500, n_clusters=4, n_features=2):
        """Generate synthetic clustering data."""
        X, y = make_blobs(n_samples=n_samples, centers=n_clusters, n_features=n_features, random_state=42)
        cols = [f'x{i}' for i in range(n_features)]
        return pd.DataFrame(X, columns=cols), pd.Series(y, name='cluster')
    
    @staticmethod
    def generate_nonlinear(n_samples=500, noise=0.1, dataset='moons'):
        """Generate non-linearly separable data."""
        if dataset == 'moons':
            X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
        elif dataset == 'circles':
            X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
        return pd.DataFrame(X, columns=['x0', 'x1']), pd.Series(y, name='target')
    
    @staticmethod
    def split_data(X, y, test_size=0.2, val_size=0.0, random_state=42):
        """Split data into train/test or train/val/test."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y)) < 50 else None)
        
        if val_size > 0:
            val_ratio = val_size / (1 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_ratio, random_state=random_state)
            return X_train, X_val, X_test, y_train, y_val, y_test
        
        return X_train, X_test, y_train, y_test
    
    @staticmethod
    def scale(X_train, X_test, method='standard'):
        """Scale features."""
        scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        return X_train_s, X_test_s, scaler
    
    @staticmethod
    def handle_missing(df, strategy='mean'):
        """Handle missing values."""
        if strategy == 'drop':
            return df.dropna()
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        if len(num_cols) > 0:
            df[num_cols] = SimpleImputer(strategy=strategy).fit_transform(df[num_cols])
        if len(cat_cols) > 0:
            df[cat_cols] = SimpleImputer(strategy='most_frequent').fit_transform(df[cat_cols])
        return df
