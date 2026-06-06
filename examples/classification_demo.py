"""Classification Demo - Compare all classifiers."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import DataLoader
from src.supervised.classification.models import ClassifierCollection


def main():
    print("=" * 60)
    print("  CLASSIFICATION DEMO")
    print("=" * 60)
    
    # Load data
    X, y = DataLoader.load_dataset('iris')
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
    X_train_s, X_test_s, _ = DataLoader.scale(X_train, X_test)
    
    print(f"\nDataset: Iris ({X.shape[0]} samples, {X.shape[1]} features)")
    print(f"Train: {len(X_train)}, Test: {len(X_test)}\n")
    
    # Compare models
    models = ['logistic_regression', 'decision_tree', 'random_forest', 'gradient_boosting', 'svm_rbf', 'knn', 'naive_bayes']
    results = ClassifierCollection.compare_all(X_train_s, X_test_s, y_train, y_test, models)
    
    print("Results:")
    print("-" * 50)
    for name, res in sorted(results.items(), key=lambda x: x[1].get('accuracy', 0), reverse=True):
        if 'accuracy' in res:
            print(f"  {name:<25} Accuracy: {res['accuracy']:.4f}")
    print("-" * 50)
    
    # Ensemble
    print("\nEnsemble (Voting):")
    ensemble = ClassifierCollection.create_ensemble(['random_forest', 'gradient_boosting', 'svm_rbf'])
    ensemble.fit(X_train_s, y_train)
    print(f"  Voting Ensemble Accuracy: {ensemble.score(X_test_s, y_test):.4f}")


if __name__ == '__main__':
    main()
