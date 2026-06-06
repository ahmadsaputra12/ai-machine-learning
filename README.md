# 🤖 AI & Machine Learning

> A comprehensive, production-ready AI & Machine Learning toolkit with 30+ algorithms, deep learning models, NLP, computer vision, reinforcement learning, and AutoML — all with a unified API.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🎯 Features

| Category | Algorithms | Count |
|----------|-----------|-------|
| 🎯 Classification | Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, SVM, KNN, Naive Bayes, MLP, AdaBoost, Extra Trees, Gradient Boosting | 14 |
| 📈 Regression | Linear, Ridge, Lasso, ElasticNet, Bayesian Ridge, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, SVR, KNN, MLP, AdaBoost, Extra Trees | 16 |
| 🔍 Clustering | K-Means, DBSCAN, Hierarchical, Gaussian Mixture, OPTICS, Mean Shift | 6 |
| 📉 Dimensionality Reduction | PCA, t-SNE, LDA, Kernel PCA, ICA, SVD | 6 |
| 🧠 Deep Learning | CNN, VGG, ResNet, Transfer Learning, LSTM, GRU, BiLSTM, GAN, Transformer | 9 |
| 💬 NLP | Text Classification, Sentiment Analysis, Text Preprocessing | 3 |
| 🤖 Reinforcement Learning | Q-Learning, SARSA, Multi-Armed Bandit | 3 |
| 👁️ Computer Vision | Image Augmentation | 1 |
| ⚡ AutoML | Automated Model Selection & Comparison | 1 |

**Total: 59+ algorithms and models**

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/emma-hughes-dev/AI-and-machine-learning.git
cd AI-and-machine-learning
pip install -r requirements.txt
```

### 3 Lines to Best Model

```python
from src.utils.data_loader import DataLoader
from src.auto_ml.automl import AutoML

X, y = DataLoader.load_dataset('iris')
X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
result = AutoML.auto_classify(X_train, X_test, y_train, y_test)
print(f"Best: {result['best_model'][0]}")
```

### Classification

```python
from src.supervised.classification.models import ClassifierCollection

# Compare all 14 classifiers
results = ClassifierCollection.compare_all(X_train, X_test, y_train, y_test)

# Create ensemble
ensemble = ClassifierCollection.create_ensemble(['random_forest', 'xgboost', 'lightgbm'])
ensemble.fit(X_train, y_train)
```

### Regression

```python
from src.supervised.regression.models import RegressorCollection

results = RegressorCollection.compare_all(X_train, X_test, y_train, y_test)
```

### Clustering

```python
from src.unsupervised.clustering.models import ClusteringCollection

# Find optimal K
elbow = ClusteringCollection.elbow_method(X, max_k=10)
print(f"Best K: {elbow['best_k']}")

# Cluster
result = ClusteringCollection.kmeans(X, n_clusters=elbow['best_k'])
```

### Deep Learning

```python
from src.deep_learning.cnn.models import CNNModels

model = CNNModels.resnet_mini(input_shape=(32, 32, 3), num_classes=10)
model.fit(X_train, y_train, epochs=50, batch_size=64)

# Transfer learning
model = CNNModels.transfer_learning(input_shape=(224, 224, 3), num_classes=5)
```

### NLP

```python
from src.nlp.models import TextClassifier

clf = TextClassifier(algorithm='logistic_regression')
clf.train(X_train_texts, y_train)
result = clf.evaluate(X_test_texts, y_test)
```

### AutoML

```python
from src.auto_ml.automl import AutoML

# Auto-find best classification model
result = AutoML.auto_classify(X_train, X_test, y_train, y_test, top_n=5)
for name, metrics in result['top_models']:
    print(f"{name}: {metrics['accuracy']:.4f}")
```

## 📁 Project Structure

```
AI-and-machine-learning/
├── src/
│   ├── supervised/
│   │   ├── classification/  # 14 classifiers
│   │   └── regression/      # 16 regressors
│   ├── unsupervised/
│   │   ├── clustering/      # 6 clustering algorithms
│   │   └── dimensionality_reduction/  # 6 DR methods
│   ├── deep_learning/
│   │   ├── cnn/             # CNN, VGG, ResNet, Transfer
│   │   ├── rnn/             # LSTM, GRU, BiLSTM
│   │   ├── gan/             # GAN
│   │   └── transformer/     # Transformer encoder
│   ├── nlp/                 # Text classification & sentiment
│   ├── reinforcement_learning/  # Q-Learning, SARSA, Bandits
│   ├── computer_vision/     # Image augmentation
│   ├── auto_ml/             # Automated model selection
│   └── utils/               # Data loader, evaluation, visualization, pipeline, callbacks
├── tests/                   # Unit tests
├── examples/                # Runnable demos
├── notebooks/               # Jupyter notebooks
├── docs/                    # Documentation
├── configs/                 # YAML configs
└── data/                    # Sample data
```

## 🛠️ Technologies

- **Scikit-learn** — Classical ML (14 classifiers, 16 regressors)
- **TensorFlow/Keras** — Deep Learning (CNN, RNN, GAN, Transformer)
- **PyTorch** — Alternative DL framework
- **XGBoost/LightGBM/CatBoost** — Gradient boosting
- **Transformers (HuggingFace)** — NLP models
- **NLTK/spaCy** — Text processing
- **Optuna** — Hyperparameter optimization
- **MLflow** — Experiment tracking
- **SHAP** — Model interpretability

## 📊 Examples

```bash
python examples/classification_demo.py
python examples/regression_demo.py
python examples/clustering_demo.py
python examples/automl_demo.py
```

## 🧪 Tests

```bash
python -m pytest tests/ -v
```

## 📖 Documentation

- [Getting Started](docs/getting_started.md)
- [API Reference](docs/api_reference.md)

## 🤝 Contributing

1. Fork the repo
2. Create feature branch (`git checkout -b feature/amazing`)
3. Commit (`git commit -m 'Add amazing feature'`)
4. Push (`git push origin feature/amazing`)
5. Open PR

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 👤 Author

**emma-hughes-dev**
- GitHub: [@emma-hughes-dev](https://github.com/emma-hughes-dev)

## ⭐ Star this repo if it helped you!
