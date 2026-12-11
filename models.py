# -*- coding: utf-8 -*-
"""
NEURAL NETWORK MODELS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)



class CIFAR10_CNN_Compact(nn.Module):
    """
    Standard PyTorch CIFAR-10 CNN
    Input: 3x32x32
    Output: 10 classes
    """

    def __init__(self):
        super(CIFAR10_CNN_Compact, self).__init__()

        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv Block 1
        x = self.pool(F.relu(self.conv1(x)))

        # Conv Block 2
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten
        x = x.view(-1, 16 * 5 * 5)

        # Fully Connected Layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x


#class CIFAR10_CNN_Compact(nn.Module):
    """
    CIFAR10 CNN with GroupNorm
    Adapted from PyTorch '60 Minute Blitz' example
    Input: 3x32x32
    Output: 10 classes
    """

    def __init__(self):
        super(CIFAR10_CNN_Compact, self).__init__()

        # Conv Block 1
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.gn1 = nn.GroupNorm(int(6 / 3), 6)

        # Pooling
        self.pool = nn.AvgPool2d(2, 2)
        # self.pool = nn.MaxPool2d(2, 2)

        # Conv Block 2
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.gn2 = nn.GroupNorm(int(16 / 4), 16)

        # Fully Connected Layers
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First Conv Block
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.gn1(x)

        # Second Conv Block
        x = self.pool(torch.tanh(self.conv2(x)))
        x = self.gn2(x)

        # Flatten
        x = x.view(-1, 16 * 5 * 5)

        # Fully Connected Layers
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)

        return x


class USPS_CNN(nn.Module):
    """
    Lightweight CNN for USPS handwritten digits
    Input: 1x16x16, Output: 10 classes
    Optimized for federated learning (low communication + fast convergence)
    """
    def __init__(self):
        super(USPS_CNN, self).__init__()
        
        # Conv layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # After pooling: 16x16 -> 8x8 -> 4x4
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Conv block 1
        x = self.pool(F.relu(self.conv1(x)))  # 16x16 -> 8x8
        
        # Conv block 2
        x = self.pool(F.relu(self.conv2(x)))  # 8x8 -> 4x4
        
        # Flatten
        x = x.view(x.size(0), -1)  # 64*4*4
        
        # Fully connected
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x


class SVHN_CNN(nn.Module):
    """
    CNN model for SVHN (Street View House Numbers) - NO BATCHNORM
    Input: 3x32x32, Output: 10 classes
    Parameters: ~1,234,442
    
    Source: Netzer, Y., et al. (2011). NIPS Workshop on Deep Learning.
    """
    def __init__(self):
        super(SVHN_CNN, self).__init__()
        # First conv: 3 -> 32 channels
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        # Second conv: 32 -> 64 channels
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        # Third conv: 64 -> 128 channels
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # After 2 pooling layers: 32x32 -> 16x16 -> 8x8
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        
    def forward(self, x):
        # First conv block
        x = self.pool(F.relu(self.conv1(x)))  # 32x32 -> 16x16
        # Second conv block
        x = self.pool(F.relu(self.conv2(x)))  # 16x16 -> 8x8
        # Third conv (no pooling)
        x = F.relu(self.conv3(x))  # 8x8
        
        x = x.view(x.size(0), -1)  # Flatten: 128*8*8 = 8192
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ResNet18_MNIST(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18_MNIST, self).__init__()
        self.resnet18 = models.resnet18(pretrained=False)
        # Keep 3 channels since data loader provides RGB
        self.resnet18.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Remove maxpool to keep spatial dimensions for 224x224 input
        self.resnet18.maxpool = nn.Identity()
        # Adjust the final FC layer
        self.resnet18.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # x shape: [batch, 3, 224, 224]
        x = self.resnet18.conv1(x)  # -> [batch, 64, 112, 112]
        x = self.resnet18.bn1(x)
        x = self.resnet18.relu(x)
        # Skip maxpool
        x = self.resnet18.layer1(x)  # -> [batch, 64, 112, 112]
        x = self.resnet18.layer2(x)  # -> [batch, 128, 56, 56]
        x = self.resnet18.layer3(x)  # -> [batch, 256, 28, 28]
        x = self.resnet18.layer4(x)  # -> [batch, 512, 14, 14]
        x = self.resnet18.avgpool(x)  # -> [batch, 512, 1, 1]
        x = torch.flatten(x, 1)  # -> [batch, 512]
        x = self.resnet18.fc(x)  # -> [batch, 10]
        return x


class ResNet18_CIFAR10(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18_CIFAR10, self).__init__()
        self.resnet18 = models.resnet18(pretrained=False)
        self.resnet18.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet18.maxpool = nn.Identity()
        self.resnet18.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        return self.resnet18(x)


class ResNet18_USPS(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18_USPS, self).__init__()
        self.resnet18 = models.resnet18(pretrained=False)
        self.resnet18.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet18.maxpool = nn.Identity()
        self.resnet18.layer4 = nn.Identity()
        self.resnet18.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.resnet18.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = self.resnet18.conv1(x)
        x = self.resnet18.bn1(x)
        x = self.resnet18.relu(x)
        x = self.resnet18.layer1(x)
        x = self.resnet18.layer2(x)
        x = self.resnet18.layer3(x)
        x = self.resnet18.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.resnet18.fc(x)
        return x


class ResNet18_SVHN(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18_SVHN, self).__init__()
        self.resnet18 = models.resnet18(pretrained=False)
        self.resnet18.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet18.maxpool = nn.Identity()
        self.resnet18.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        return self.resnet18(x)


def create_model(dataset_name, model_type="CNN"):
    if dataset_name == "MNIST":
        if model_type == "CNN":
            return MNIST_CNN()
        elif model_type == "ResNet18":
            return ResNet18_MNIST()
    elif dataset_name == "CIFAR10":
        if model_type == "CNN":
            return CIFAR10_CNN_Compact()
        elif model_type == "ResNet18":
            return ResNet18_CIFAR10()
    elif dataset_name == "USPS":
        if model_type == "CNN":
            return USPS_CNN()
        elif model_type == "ResNet18":
            return ResNet18_USPS()
    elif dataset_name == "SVHN":
        if model_type == "CNN":
            return SVHN_CNN()
        elif model_type == "ResNet18":
            return ResNet18_SVHN()
    else:
        raise ValueError("Unknown dataset: {}".format(dataset_name))


def get_model_parameter_count(model):
    return sum(p.numel() for p in model.parameters())