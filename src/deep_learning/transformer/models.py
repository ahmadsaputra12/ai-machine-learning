"""Transformer Models."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class TransformerModels:
    """Transformer-based architectures."""
    
    @staticmethod
    def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
        """Single transformer encoder block."""
        attn = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization(epsilon=1e-6)(inputs + attn)
        ff = layers.Dense(ff_dim, activation='relu')(out1)
        ff = layers.Dense(inputs.shape[-1])(ff)
        ff = layers.Dropout(dropout)(ff)
        return layers.LayerNormalization(epsilon=1e-6)(out1 + ff)
    
    @staticmethod
    def classification_transformer(input_shape, num_classes, head_size=64, num_heads=4, ff_dim=128, num_blocks=2, dropout=0.1):
        """Transformer for classification tasks."""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        for _ in range(num_blocks):
            x = TransformerModels.transformer_encoder(x, head_size, num_heads, ff_dim, dropout)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def positional_encoding(max_len, d_model):
        """Sinusoidal positional encoding."""
        positions = np.arange(max_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = positions / np.power(10000, (2 * (dims // 2)) / d_model)
        angles[:, 0::2] = np.sin(angles[:, 0::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        return tf.cast(angles[np.newaxis, :, :], dtype=tf.float32)
    
    @staticmethod
    def time_series_transformer(input_shape, forecast_horizon=1, head_size=64, num_heads=4, ff_dim=128, num_blocks=2):
        """Transformer for time series forecasting."""
        inputs = layers.Input(shape=input_shape)
        x = layers.Dense(head_size)(inputs)
        for _ in range(num_blocks):
            x = TransformerModels.transformer_encoder(x, head_size, num_heads, ff_dim)
        x = layers.GlobalAveragePooling1D()(x)
        outputs = layers.Dense(forecast_horizon)(x)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
