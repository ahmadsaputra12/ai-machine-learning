"""Model Evaluation Metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)
from sklearn.model_selection import cross_val_score, learning_curve


class ModelEvaluator:
    """Comprehensive model evaluation toolkit."""
    
    @staticmethod
    def classification_metrics(y_true, y_pred, y_proba=None, average='weighted'):
        """Calculate all classification metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1': f1_score(y_true, y_pred, average=average, zero_division=0),
        }
        if y_proba is not None:
            try:
                if y_proba.ndim == 1:
                    metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
                else:
                    metrics['auc_roc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average=average)
            except:
                pass
        return metrics
    
    @staticmethod
    def regression_metrics(y_true, y_pred):
        """Calculate all regression metrics."""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
        }
    
    @staticmethod
    def clustering_metrics(X, labels):
        """Calculate clustering quality metrics."""
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        result = {'n_clusters': n_clusters}
        if n_clusters >= 2:
            mask = np.array(labels) != -1
            if mask.sum() > n_clusters:
                result['silhouette'] = silhouette_score(X[mask], np.array(labels)[mask])
                result['calinski_harabasz'] = calinski_harabasz_score(X[mask], np.array(labels)[mask])
                result['davies_bouldin'] = davies_bouldin_score(X[mask], np.array(labels)[mask])
        return result
    
    @staticmethod
    def cross_validate(model, X, y, cv=5, scoring='accuracy'):
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        return {'mean': scores.mean(), 'std': scores.std(), 'scores': scores}
    
    @staticmethod
    def compare_models(models_dict, X_test, y_test, task='classification'):
        """Compare multiple models side by side."""
        results = {}
        for name, model in models_dict.items():
            y_pred = model.predict(X_test)
            if task == 'classification':
                y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                results[name] = ModelEvaluator.classification_metrics(y_test, y_pred, y_proba)
            else:
                results[name] = ModelEvaluator.regression_metrics(y_test, y_pred)
        return results
