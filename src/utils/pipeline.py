"""ML Pipeline Utilities."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


class MLPipeline:
    """Build and manage ML pipelines."""
    
    @staticmethod
    def build_pipeline(model, scale=True, poly_degree=None, feature_selection=None):
        """Build a sklearn pipeline."""
        steps = []
        if scale:
            steps.append(('scaler', StandardScaler()))
        if poly_degree:
            steps.append(('poly', PolynomialFeatures(degree=poly_degree, include_bias=False)))
        if feature_selection:
            steps.append(('selector', SelectKBest(k=feature_selection)))
        steps.append(('model', model))
        return Pipeline(steps)
    
    @staticmethod
    def grid_search(model, param_grid, X, y, cv=5, scoring='accuracy', n_jobs=-1):
        """Perform grid search."""
        gs = GridSearchCV(model, param_grid, cv=cv, scoring=scoring, n_jobs=n_jobs)
        gs.fit(X, y)
        return {'best_params': gs.best_params_, 'best_score': gs.best_score_, 'best_model': gs.best_estimator_}
    
    @staticmethod
    def random_search(model, param_distributions, X, y, n_iter=50, cv=5, scoring='accuracy'):
        """Perform random search."""
        rs = RandomizedSearchCV(model, param_distributions, n_iter=n_iter, cv=cv, scoring=scoring, random_state=42)
        rs.fit(X, y)
        return {'best_params': rs.best_params_, 'best_score': rs.best_score_, 'best_model': rs.best_estimator_}
