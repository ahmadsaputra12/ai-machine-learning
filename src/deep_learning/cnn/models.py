"""CNN Models for Image Classification."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class CNNModels:
    """CNN architectures for image classification."""
    
    @staticmethod
    def simple_cnn(input_shape=(28, 28, 1), num_classes=10):
        """Simple CNN for basic image tasks."""
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def vgg_style(input_shape=(32, 32, 3), num_classes=10):
        """VGG-style CNN with batch normalization."""
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def residual_block(x, filters, stride=1):
        """Residual block for building ResNet-like models."""
        shortcut = x
        x = layers.Conv2D(filters, (3, 3), strides=stride, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        if stride != 1:
            shortcut = layers.Conv2D(filters, (1, 1), strides=stride)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)
        return x
    
    @staticmethod
    def resnet_mini(input_shape=(32, 32, 3), num_classes=10):
        """Mini ResNet with residual connections."""
        inputs = layers.Input(shape=input_shape)
        x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = CNNModels.residual_block(x, 32)
        x = CNNModels.residual_block(x, 64, stride=2)
        x = CNNModels.residual_block(x, 128, stride=2)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def transfer_learning(input_shape=(224, 224, 3), num_classes=10, base_model_name='mobilenet'):
        """Transfer learning with pretrained model."""
        base_models = {
            'mobilenet': keras.applications.MobileNetV2,
            'resnet50': keras.applications.ResNet50V2,
            'efficientnet': keras.applications.EfficientNetB0,
        }
        base_cls = base_models.get(base_model_name, keras.applications.MobileNetV2)
        base = base_cls(input_shape=input_shape, include_top=False, weights='imagenet')
        base.trainable = False
        
        model = keras.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax'),
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
