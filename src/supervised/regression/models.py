"""Regression Models Collection."""

import numpy as np
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                    BayesianRidge, SGDRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                                AdaBoostRegressor, ExtraTreesRegressor, BaggingRegressor,
                                VotingRegressor, StackingRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_squared_error


class RegressorCollection:
    """Unified interface for all regression models."""
    
    MODELS = {
        'linear_regression': lambda: LinearRegression(),
        'ridge': lambda: Ridge(alpha=1.0),
        'lasso': lambda: Lasso(alpha=1.0),
        'elastic_net': lambda: ElasticNet(alpha=1.0),
        'bayesian_ridge': lambda: BayesianRidge(),
        'decision_tree': lambda: DecisionTreeRegressor(random_state=42),
        'random_forest': lambda: RandomForestRegressor(n_estimators=100, random_state=42),
        'gradient_boosting': lambda: GradientBoostingRegressor(n_estimators=100, random_state=42),
        'adaboost': lambda: AdaBoostRegressor(n_estimators=100, random_state=42),
        'extra_trees': lambda: ExtraTreesRegressor(n_estimators=100, random_state=42),
        'svr': lambda: SVR(kernel='rbf'),
        'knn': lambda: KNeighborsRegressor(n_neighbors=5),
        'mlp': lambda: MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
        'xgboost': lambda: XGBRegressor(n_estimators=100, random_state=42),
        'lightgbm': lambda: LGBMRegressor(n_estimators=100, verbose=-1, random_state=42),
        'catboost': lambda: CatBoostRegressor(iterations=100, verbose=0, random_state=42),
    }
    
    @classmethod
    def get_model(cls, name):
        if name not in cls.MODELS:
            raise ValueError(f"Model '{name}' not found. Available: {list(cls.MODELS.keys())}")
        return cls.MODELS[name]()
    
    @classmethod
    def get_all_models(cls):
        return {name: factory() for name, factory in cls.MODELS.items()}
    
    @classmethod
    def compare_all(cls, X_train, X_test, y_train, y_test, models_subset=None):
        """Train and compare all regressors."""
        models = cls.get_all_models() if models_subset is None else {k: cls.MODELS[k]() for k in models_subset}
        results = {}
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                results[name] = {
                    'r2': r2_score(y_test, y_pred),
                    'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                    'mae': np.mean(np.abs(y_test - y_pred)),
                    'model': model,
                }
            except Exception as e:
                results[name] = {'error': str(e)}
        return results
    
    @classmethod
    def create_ensemble(cls, model_names=None, method='voting'):
        """Create an ensemble of regressors."""
        if model_names is None:
            model_names = ['random_forest', 'gradient_boosting', 'xgboost']
        estimators = [(name, cls.MODELS[name]()) for name in model_names]
        if method == 'voting':
            return VotingRegressor(estimators=estimators)
        elif method == 'stacking':
            return StackingRegressor(estimators=estimators, final_estimator=LinearRegression())
    
    @classmethod
    def cross_validate_all(cls, X, y, cv=5, scoring='r2'):
        """Cross-validate all regressors."""
        results = {}
        for name, factory in cls.MODELS.items():
            try:
                model = factory()
                scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
                results[name] = {'mean': scores.mean(), 'std': scores.std()}
            except Exception as e:
                results[name] = {'error': str(e)}
        return results
