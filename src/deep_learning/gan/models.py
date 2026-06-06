"""GAN Models for Generative Tasks."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class GANModels:
    """GAN architectures."""
    
    @staticmethod
    def build_generator(latent_dim=100, output_shape=(28, 28, 1)):
        model = keras.Sequential([
            layers.Input(shape=(latent_dim,)),
            layers.Dense(256),
            layers.LeakyReLU(0.2),
            layers.Dense(512),
            layers.LeakyReLU(0.2),
            layers.Dense(1024),
            layers.LeakyReLU(0.2),
            layers.Dense(np.prod(output_shape), activation='tanh'),
            layers.Reshape(output_shape),
        ])
        return model
    
    @staticmethod
    def build_discriminator(input_shape=(28, 28, 1)):
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Flatten(),
            layers.Dense(512),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            layers.Dense(256),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid'),
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    @staticmethod
    def build_gan(generator, discriminator, latent_dim=100):
        discriminator.trainable = False
        model = keras.Sequential([generator, discriminator])
        model.compile(optimizer='adam', loss='binary_crossentropy')
        return model
    
    @staticmethod
    def train_step(generator, discriminator, gan, X_train, latent_dim=100, batch_size=128):
        """Single training step for GAN."""
        half_batch = batch_size // 2
        
        # Train discriminator
        idx = np.random.randint(0, X_train.shape[0], half_batch)
        real_imgs = X_train[idx]
        noise = np.random.normal(0, 1, (half_batch, latent_dim))
        fake_imgs = generator.predict(noise, verbose=0)
        
        d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((half_batch, 1)))
        d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((half_batch, 1)))
        
        # Train generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))
        
        return {'d_loss': 0.5 * np.add(d_loss_real[0], d_loss_fake[0]), 'g_loss': g_loss}
