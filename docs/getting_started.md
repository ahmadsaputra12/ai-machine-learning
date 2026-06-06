# Getting Started

## Installation

```bash
git clone https://github.com/emma-hughes-dev/AI-and-machine-learning.git
cd AI-and-machine-learning
pip install -r requirements.txt
```

## Quick Start

```python
from src.utils.data_loader import DataLoader
from src.supervised.classification.models import ClassifierCollection
from src.auto_ml.automl import AutoML

# Load data
X, y = DataLoader.load_dataset('iris')
X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)

# Auto-find best model
result = AutoML.auto_classify(X_train, X_test, y_train, y_test)
print(f"Best: {result['best_model'][0]} - {result['best_model'][1]['accuracy']:.4f}")
```

## Available Algorithms

### Classification (14 models)
logistic_regression, decision_tree, random_forest, gradient_boosting, adaboost, extra_trees, svm_rbf, svm_linear, knn, naive_bayes, mlp, xgboost, lightgbm, catboost

### Regression (16 models)
linear_regression, ridge, lasso, elastic_net, bayesian_ridge, decision_tree, random_forest, gradient_boosting, adaboost, extra_trees, svr, knn, mlp, xgboost, lightgbm, catboost

### Clustering
kmeans, dbscan, hierarchical, gaussian_mixture, optics, mean_shift

### Deep Learning
CNN (simple, VGG, ResNet, Transfer Learning), RNN (LSTM, GRU, Bidirectional), GAN, Transformer

### NLP
Text Classification, Sentiment Analysis

### Reinforcement Learning
Q-Learning, SARSA, Multi-Armed Bandit
