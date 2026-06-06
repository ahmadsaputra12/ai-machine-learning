"""Training Callbacks and Utilities."""

import time
import json
import os
from typing import Dict, List


class TrainingLogger:
    """Log training progress."""
    
    def __init__(self):
        self.history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [], 'epoch': [], 'time': []}
        self.start_time = None
    
    def start(self):
        self.start_time = time.time()
    
    def log_epoch(self, epoch, metrics):
        elapsed = time.time() - self.start_time if self.start_time else 0
        self.history['epoch'].append(epoch)
        self.history['time'].append(elapsed)
        for k, v in metrics.items():
            if k not in self.history:
                self.history[k] = []
            self.history[k].append(v)
    
    def get_history(self):
        return self.history
    
    def summary(self):
        if not self.history['loss']:
            return "No training data logged."
        return {
            'total_epochs': len(self.history['epoch']),
            'final_loss': self.history['loss'][-1],
            'best_loss': min(self.history['loss']),
            'total_time': self.history['time'][-1] if self.history['time'] else 0,
        }
    
    def save(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)


class EarlyStopping:
    """Early stopping callback."""
    
    def __init__(self, patience=10, min_delta=1e-4, monitor='val_loss'):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.best_value = None
        self.counter = 0
        self.should_stop = False
    
    def __call__(self, current_value):
        if self.best_value is None:
            self.best_value = current_value
            return False
        
        if current_value < self.best_value - self.min_delta:
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop
