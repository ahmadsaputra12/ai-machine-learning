"""AutoML Demo - Automated model selection."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.auto_ml.automl import AutoML


def main():
    print("=" * 60)
    print("  AUTOML DEMO")
    print("=" * 60)
    
    # Classification
    print("\n--- Auto Classification (Wine Dataset) ---")
    X, y = DataLoader.load_dataset('wine')
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
    result = AutoML.auto_classify(X_train, X_test, y_train, y_test, top_n=3)
    
    print("\nTop 3 Models:")
    for name, res in result['top_models']:
        print(f"  {name:<25} Accuracy: {res['accuracy']:.4f}")
    
    # Regression
    print("\n--- Auto Regression ---")
    X, y = DataLoader.generate_regression(n_samples=1000)
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
    result = AutoML.auto_regress(X_train, X_test, y_train, y_test, top_n=3)
    
    print("\nTop 3 Models:")
    for name, res in result['top_models']:
        print(f"  {name:<25} R2: {res['r2']:.4f}")


if __name__ == '__main__':
    main()
