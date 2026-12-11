# models.py
"""Neural network models for federated learning"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNIST_CNN(nn.Module):
    """
    CNN model for MNIST classification
    
    Architecture:
    - Conv1: 1 -> 32 channels, 3x3 kernel, padding=1
    - MaxPool: 2x2
    - Conv2: 32 -> 64 channels, 3x3 kernel, padding=1
    - MaxPool: 2x2
    - FC1: 64*7*7 -> 128
    - FC2: 128 -> 10 (output classes)
    """
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        # First convolutional layer + pooling
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        
        # Second convolutional layer + pooling
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x


def count_parameters(model):
    """Count total number of parameters in model"""
    return sum(p.numel() for p in model.parameters())


def get_model_size(model):
    """Get model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / (1024 ** 2)  # Size in MB


