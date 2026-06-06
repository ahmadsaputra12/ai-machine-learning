# API Reference

## DataLoader
- `load_dataset(name)` - Load sklearn built-in dataset
- `generate_classification(n_samples, n_features, n_classes)` - Generate synthetic data
- `generate_regression(n_samples, n_features, noise)` - Generate regression data
- `generate_clustering(n_samples, n_clusters)` - Generate clustering data
- `split_data(X, y, test_size, val_size)` - Split into train/test
- `scale(X_train, X_test, method)` - Standard/MinMax scaling
- `handle_missing(df, strategy)` - Handle missing values

## ClassifierCollection
- `get_model(name)` - Get a single classifier
- `get_all_models()` - Get all classifiers
- `compare_all(X_train, X_test, y_train, y_test)` - Train & compare all
- `create_ensemble(model_names, method)` - Create voting/stacking ensemble
- `cross_validate_all(X, y)` - Cross-validate all models

## RegressorCollection
- Same interface as ClassifierCollection for regression

## ClusteringCollection
- `kmeans(X, n_clusters)` - K-Means clustering
- `dbscan(X, eps, min_samples)` - DBSCAN clustering
- `hierarchical(X, n_clusters, linkage)` - Hierarchical clustering
- `gaussian_mixture(X, n_components)` - Gaussian Mixture Model
- `elbow_method(X, max_k)` - Find optimal K
- `evaluate(X, labels)` - Silhouette, Calinski-Harabasz

## DimReductionCollection
- `pca(X, n_components)` - PCA
- `tsne(X, n_components, perplexity)` - t-SNE
- `lda(X, y, n_components)` - Linear Discriminant Analysis

## CNNModels
- `simple_cnn(input_shape, num_classes)` - Basic CNN
- `vgg_style(input_shape, num_classes)` - VGG with batch norm
- `resnet_mini(input_shape, num_classes)` - ResNet with residual blocks
- `transfer_learning(input_shape, num_classes, base_model_name)` - Transfer learning

## RNNModels
- `lstm(input_shape, num_classes)` - LSTM model
- `bidirectional_lstm(input_shape, num_classes)` - Bidirectional LSTM
- `gru_model(input_shape, num_classes)` - GRU model
- `text_generator_lstm(vocab_size, ...)` - Text generation LSTM

## AutoML
- `auto_classify(X_train, X_test, y_train, y_test)` - Auto find best classifier
- `auto_regress(X_train, X_test, y_train, y_test)` - Auto find best regressor

## ModelEvaluator
- `classification_metrics(y_true, y_pred, y_proba)` - All classification metrics
- `regression_metrics(y_true, y_pred)` - All regression metrics
- `clustering_metrics(X, labels)` - Clustering quality metrics
- `cross_validate(model, X, y)` - Cross-validation
- `compare_models(models_dict, X_test, y_test)` - Compare multiple models

## Visualizer
- `plot_confusion_matrix()` - Confusion matrix
- `plot_roc_curve()` - ROC curve
- `plot_feature_importance()` - Feature importance bar chart
- `plot_learning_curve()` - Learning curve
- `plot_clusters_2d()` - 2D cluster visualization
- `plot_training_history()` - Training loss/accuracy curves
- `plot_decision_boundary()` - 2D decision boundary
- `plot_correlation_heatmap()` - Feature correlation
