"""NLP Models and Classifiers."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


class TextClassifier:
    """Text classification with multiple algorithms."""
    
    ALGORITHMS = {
        'naive_bayes': lambda: MultinomialNB(),
        'logistic_regression': lambda: LogisticRegression(max_iter=1000),
        'svm': lambda: LinearSVC(max_iter=2000),
    }
    
    def __init__(self, algorithm='naive_bayes', max_features=10000, ngram_range=(1, 2)):
        clf = self.ALGORITHMS.get(algorithm, lambda: MultinomialNB())()
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)),
            ('clf', clf),
        ])
        self.algorithm = algorithm
    
    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.pipeline.predict(X)
    
    def evaluate(self, X_test, y_test, class_names=None):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=class_names, output_dict=True),
        }


class SentimentAnalyzer:
    """Sentiment analysis using ML."""
    
    def __init__(self):
        self.classifier = TextClassifier(algorithm='logistic_regression')
        self.labels = {0: 'Negative', 1: 'Positive'}
    
    def train(self, X_train, y_train):
        self.classifier.train(X_train, y_train)
        return self
    
    def predict(self, texts):
        preds = self.classifier.predict(texts)
        return [self.labels.get(p, 'Unknown') for p in preds]
    
    def predict_with_confidence(self, texts):
        preds = self.classifier.pipeline.predict(texts)
        probas = self.classifier.pipeline.predict_proba(texts)
        results = []
        for pred, proba in zip(preds, probas):
            results.append({
                'sentiment': self.labels.get(pred, 'Unknown'),
                'confidence': float(max(proba)),
                'probabilities': {self.labels.get(i, str(i)): float(p) for i, p in enumerate(proba)},
            })
        return results
