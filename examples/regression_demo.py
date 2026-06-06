"""Regression Demo - Compare all regressors."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.supervised.regression.models import RegressorCollection


def main():
    print("=" * 60)
    print("  REGRESSION DEMO")
    print("=" * 60)
    
    X, y = DataLoader.generate_regression(n_samples=1000, n_features=10)
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
    
    print(f"\nSynthetic: {X.shape[0]} samples, {X.shape[1]} features\n")
    
    models = ['linear_regression', 'ridge', 'lasso', 'random_forest', 'gradient_boosting', 'xgboost']
    results = RegressorCollection.compare_all(X_train, X_test, y_train, y_test, models)
    
    print("Results:")
    print("-" * 60)
    for name, res in sorted(results.items(), key=lambda x: x[1].get('r2', 0), reverse=True):
        if 'r2' in res:
            print(f"  {name:<25} R2: {res['r2']:.4f}  RMSE: {res['rmse']:.4f}")
    print("-" * 60)


if __name__ == '__main__':
    main()
