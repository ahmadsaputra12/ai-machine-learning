"""ML Visualization Utilities."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.decomposition import PCA


class Visualizer:
    """Visualization tools for ML analysis."""
    
    def __init__(self, style='seaborn-v0_8-whitegrid'):
        try:
            plt.style.use(style)
        except:
            pass
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None, title='Confusion Matrix'):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap='Blues')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(self, y_true, y_proba, title='ROC Curve'):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, feature_names, importance, title='Feature Importance', top_n=20):
        idx = np.argsort(importance)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        ax.barh(range(len(idx)), importance[idx][::-1])
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([feature_names[i] for i in idx][::-1])
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_learning_curve(self, train_sizes, train_mean, train_std, val_mean, val_std, title='Learning Curve'):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)
        ax.plot(train_sizes, train_mean, 'o-', label='Training Score')
        ax.plot(train_sizes, val_mean, 'o-', label='Validation Score')
        ax.set_xlabel('Training Size')
        ax.set_ylabel('Score')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        return fig
    
    def plot_clusters_2d(self, X, labels, centers=None, title='Clusters'):
        if X.shape[1] > 2:
            X = PCA(n_components=2).fit_transform(X)
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, edgecolors='black', linewidth=0.5)
        if centers is not None:
            c2d = PCA(n_components=2).fit_transform(centers) if centers.shape[1] > 2 else centers
            ax.scatter(c2d[:, 0], c2d[:, 1], c='red', marker='X', s=200, edgecolors='black', label='Centers')
            ax.legend()
        plt.colorbar(scatter)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_training_history(self, history, title='Training History'):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        if 'loss' in history:
            axes[0].plot(history['loss'], label='Train')
        if 'val_loss' in history:
            axes[0].plot(history['val_loss'], label='Val')
        axes[0].set_title('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        if 'accuracy' in history:
            axes[1].plot(history['accuracy'], label='Train')
        if 'val_accuracy' in history:
            axes[1].plot(history['val_accuracy'], label='Val')
        axes[1].set_title('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_decision_boundary(self, X, y, model, title='Decision Boundary'):
        if X.shape[1] > 2:
            X = PCA(n_components=2).fit_transform(X)
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_correlation_heatmap(self, df, title='Correlation Matrix'):
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax, center=0)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
