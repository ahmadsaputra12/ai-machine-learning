"""RNN/LSTM Models for Sequential Data."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class RNNModels:
    """RNN architectures for sequence tasks."""
    
    @staticmethod
    def simple_rnn(input_shape, num_classes):
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.SimpleRNN(128, return_sequences=True),
            layers.Dropout(0.2),
            layers.SimpleRNN(64),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def lstm(input_shape, num_classes):
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(64),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def bidirectional_lstm(input_shape, num_classes):
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
            layers.Dropout(0.2),
            layers.Bidirectional(layers.LSTM(64)),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def gru_model(input_shape, num_classes):
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.GRU(128, return_sequences=True),
            layers.Dropout(0.2),
            layers.GRU(64),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def text_generator_lstm(vocab_size, embedding_dim=128, rnn_units=256, seq_length=50):
        model = keras.Sequential([
            layers.Input(shape=(seq_length,)),
            layers.Embedding(vocab_size, embedding_dim),
            layers.LSTM(rnn_units, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(rnn_units),
            layers.Dropout(0.2),
            layers.Dense(vocab_size, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
