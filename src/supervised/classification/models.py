"""Classification Models Collection."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, 
                               AdaBoostClassifier, ExtraTreesClassifier, BaggingClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report


class ClassifierCollection:
    """Unified interface for all classification models."""
    
    MODELS = {
        'logistic_regression': lambda: LogisticRegression(max_iter=1000, random_state=42),
        'decision_tree': lambda: DecisionTreeClassifier(random_state=42),
        'random_forest': lambda: RandomForestClassifier(n_estimators=100, random_state=42),
        'gradient_boosting': lambda: GradientBoostingClassifier(n_estimators=100, random_state=42),
        'adaboost': lambda: AdaBoostClassifier(n_estimators=100, random_state=42),
        'extra_trees': lambda: ExtraTreesClassifier(n_estimators=100, random_state=42),
        'svm_rbf': lambda: SVC(kernel='rbf', probability=True, random_state=42),
        'svm_linear': lambda: SVC(kernel='linear', probability=True, random_state=42),
        'knn': lambda: KNeighborsClassifier(n_neighbors=5),
        'naive_bayes': lambda: GaussianNB(),
        'mlp': lambda: MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
        'xgboost': lambda: XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42),
        'lightgbm': lambda: LGBMClassifier(n_estimators=100, verbose=-1, random_state=42),
        'catboost': lambda: CatBoostClassifier(iterations=100, verbose=0, random_state=42),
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
        """Train and compare all (or selected) classifiers."""
        models = cls.get_all_models() if models_subset is None else {k: cls.MODELS[k]() for k in models_subset}
        results = {}
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                results[name] = {
                    'accuracy': accuracy_score(y_test, y_pred),
                    'report': classification_report(y_test, y_pred, output_dict=True),
                    'model': model,
                }
            except Exception as e:
                results[name] = {'error': str(e)}
        return results
    
    @classmethod
    def create_ensemble(cls, model_names=None, method='voting', voting='soft'):
        """Create an ensemble of classifiers."""
        if model_names is None:
            model_names = ['random_forest', 'gradient_boosting', 'xgboost']
        
        estimators = [(name, cls.MODELS[name]()) for name in model_names]
        
        if method == 'voting':
            return VotingClassifier(estimators=estimators, voting=voting)
        elif method == 'stacking':
            return StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
        elif method == 'bagging':
            return BaggingClassifier(estimator=estimators[0][1], n_estimators=10, random_state=42)
    
    @classmethod
    def cross_validate_all(cls, X, y, cv=5, scoring='accuracy'):
        """Cross-validate all models."""
        results = {}
        for name, factory in cls.MODELS.items():
            try:
                model = factory()
                scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
                results[name] = {'mean': scores.mean(), 'std': scores.std()}
            except Exception as e:
                results[name] = {'error': str(e)}
        return results
