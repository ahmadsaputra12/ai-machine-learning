"""Computer Vision Models and Utilities."""

import numpy as np


class ImageAugmentor:
    """Simple image augmentation utilities."""
    
    @staticmethod
    def horizontal_flip(images):
        return np.flip(images, axis=2)
    
    @staticmethod
    def vertical_flip(images):
        return np.flip(images, axis=1)
    
    @staticmethod
    def add_noise(images, noise_factor=0.1):
        noise = np.random.normal(0, noise_factor, images.shape)
        return np.clip(images + noise, 0, 1)
    
    @staticmethod
    def adjust_brightness(images, factor=1.2):
        return np.clip(images * factor, 0, 1)
    
    @staticmethod
    def random_crop(images, crop_size):
        h, w = crop_size
        crops = []
        for img in images:
            top = np.random.randint(0, img.shape[0] - h)
            left = np.random.randint(0, img.shape[1] - w)
            crops.append(img[top:top+h, left:left+w])
        return np.array(crops)
