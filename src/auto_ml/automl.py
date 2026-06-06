"""AutoML - Automated Machine Learning."""

import numpy as np
from sklearn.model_selection import cross_val_score
from ..supervised.classification.models import ClassifierCollection
from ..supervised.regression.models import RegressorCollection
from ..utils.evaluation import ModelEvaluator


class AutoML:
    """Automated model selection and comparison."""
    
    @staticmethod
    def auto_classify(X_train, X_test, y_train, y_test, top_n=5, cv=5):
        """Automatically find best classification model."""
        results = ClassifierCollection.compare_all(X_train, X_test, y_train, y_test)
        ranked = sorted(
            [(name, r) for name, r in results.items() if 'accuracy' in r],
            key=lambda x: x[1]['accuracy'], reverse=True
        )
        return {
            'best_model': ranked[0] if ranked else None,
            'top_models': ranked[:top_n],
            'all_results': results,
        }
    
    @staticmethod
    def auto_regress(X_train, X_test, y_train, y_test, top_n=5):
        """Automatically find best regression model."""
        results = RegressorCollection.compare_all(X_train, X_test, y_train, y_test)
        ranked = sorted(
            [(name, r) for name, r in results.items() if 'r2' in r],
            key=lambda x: x[1]['r2'], reverse=True
        )
        return {
            'best_model': ranked[0] if ranked else None,
            'top_models': ranked[:top_n],
            'all_results': results,
        }
    
    @staticmethod
    def cross_validate_top(models_dict, X, y, cv=5, scoring='accuracy'):
        """Cross-validate multiple models."""
        results = {}
        for name, model in models_dict.items():
            try:
                scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
                results[name] = {'mean': scores.mean(), 'std': scores.std()}
            except:
                results[name] = {'error': 'Failed'}
        return results
