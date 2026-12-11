# -*- coding: utf-8 -*-
"""
DATA LOADING AND DISTRIBUTION
"""

import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, TensorDataset
import os
import bz2
from urllib.request import urlretrieve
from collections import Counter

def get_transforms(dataset_name, model_type="CNN"):
    if dataset_name == "MNIST":
        if model_type == "CNN":
            train_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            test_transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    elif dataset_name == "CIFAR10":
        if model_type == "CNN":
            train_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        else:
            train_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            test_transform = transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    elif dataset_name == "USPS":
        if model_type == "CNN":
            train_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            test_transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    elif dataset_name == "SVHN":
        if model_type == "CNN":
            train_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            test_transform = transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    else:
        raise ValueError("Unknown dataset: {}".format(dataset_name))
    
    return train_transform, test_transform


def parse_libsvm_usps(filepath):
    with bz2.open(filepath, 'rt') as f:
        lines = f.readlines()
    
    data = []
    labels = []
    max_idx = 256
    
    for line in lines:
        parts = line.strip().split()
        label = int(parts[0])
        if label == 10:
            label = 0
        
        features = [0.0] * max_idx
        for part in parts[1:]:
            if ':' in part:
                idx_val = part.split(':')
                idx = int(idx_val[0]) - 1
                val = float(idx_val[1])
                if idx < max_idx:
                    features[idx] = val
        
        data.append(features)
        labels.append(label)
    
    return np.array(data, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_usps_manual(data_dir, train_transform, test_transform):
    train_url = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2"
    test_url = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2"
    
    train_path = os.path.join(data_dir, 'usps.bz2')
    test_path = os.path.join(data_dir, 'usps.t.bz2')
    
    if not os.path.exists(train_path):
        print("  Downloading USPS training data...")
        urlretrieve(train_url, train_path)
    
    if not os.path.exists(test_path):
        print("  Downloading USPS test data...")
        urlretrieve(test_url, test_path)
    
    print("  Parsing USPS training data...")
    train_data, train_labels = parse_libsvm_usps(train_path)
    print("  Parsing USPS test data...")
    test_data, test_labels = parse_libsvm_usps(test_path)
    
    train_data = train_data.reshape(-1, 1, 16, 16)
    test_data = test_data.reshape(-1, 1, 16, 16)
    
    train_data = torch.FloatTensor(train_data)
    train_labels = torch.LongTensor(train_labels)
    test_data = torch.FloatTensor(test_data)
    test_labels = torch.LongTensor(test_labels)
    
    if train_transform:
        transformed_train = []
        for i in range(len(train_data)):
            img = train_transform(train_data[i])
            transformed_train.append(img)
        train_data = torch.stack(transformed_train)
    
    if test_transform:
        transformed_test = []
        for i in range(len(test_data)):
            img = test_transform(test_data[i])
            transformed_test.append(img)
        test_data = torch.stack(transformed_test)
    
    train_dataset = TensorDataset(train_data, train_labels)
    test_dataset = TensorDataset(test_data, test_labels)
    
    print("  ✓ Loaded USPS dataset manually: {} train, {} test samples".format(
        len(train_dataset), len(test_dataset)))
    
    return train_dataset, test_dataset


def print_data_distribution(client_datasets, num_classes=10):
    print("\n  DATA DISTRIBUTION AMONG CLIENTS:")
    print("  " + "-" * 70)
    print("  Client | Total | Class Distribution (0-9)")
    print("  " + "-" * 70)
    
    for client_id, dataset in enumerate(client_datasets):
        if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
            indices = dataset.indices
            if hasattr(dataset.dataset, 'targets'):
                labels = [dataset.dataset.targets[i] for i in indices]
            elif hasattr(dataset.dataset, 'labels'):
                labels = [dataset.dataset.labels[i] for i in indices]
            else:
                labels = [dataset.dataset[i][1] for i in range(len(dataset))]
        else:
            labels = [dataset[i][1].item() for i in range(len(dataset))]
        
        counter = Counter(labels)
        total = len(labels)
        
        dist_str = ""
        for class_id in range(num_classes):
            count = counter.get(class_id, 0)
            percentage = (count / total) * 100
            dist_str += "{:3d}({:4.1f}%) ".format(count, percentage)
        
        print("  {:6d} | {:5d} | {}".format(client_id, total, dist_str))
    
    print("  " + "-" * 70)


def prepare_data(num_clients, alpha=0.5, dataset_name="MNIST", model_type="CNN", print_distribution=True):
    train_transform, test_transform = get_transforms(dataset_name, model_type)
    num_classes = 10
    
    data_dir = os.path.join('./data', dataset_name.lower())
    os.makedirs(data_dir, exist_ok=True)
    
    if dataset_name == "MNIST":
        train_dataset = datasets.MNIST(data_dir, train=True, download=True, 
                                      transform=train_transform)
        test_dataset = datasets.MNIST(data_dir, train=False, 
                                     transform=test_transform)
    
    elif dataset_name == "CIFAR10":
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, 
                                        transform=train_transform)
        test_dataset = datasets.CIFAR10(data_dir, train=False, 
                                       transform=test_transform)
    
    elif dataset_name == "USPS":
        try:
            train_dataset = datasets.USPS(data_dir, train=True, download=True, 
                                         transform=train_transform)
            test_dataset = datasets.USPS(data_dir, train=False, 
                                        transform=test_transform)
            print("  ✓ Loaded USPS dataset via torchvision: {} train, {} test samples".format(
                len(train_dataset), len(test_dataset)))
        except Exception as e:
            print("  Torchvision USPS failed ({}), attempting manual download...".format(str(e)))
            train_dataset, test_dataset = load_usps_manual(data_dir, train_transform, test_transform)
    
    elif dataset_name == "SVHN":
        train_dataset = datasets.SVHN(data_dir, split='train', download=True, 
                                     transform=train_transform)
        test_dataset = datasets.SVHN(data_dir, split='test', download=True, 
                                    transform=test_transform)
        
        if hasattr(train_dataset, 'labels'):
            train_dataset.labels = train_dataset.labels % 10
        if hasattr(test_dataset, 'labels'):
            test_dataset.labels = test_dataset.labels % 10
        
        print("  ✓ Loaded SVHN dataset: {} train, {} test samples".format(
            len(train_dataset), len(test_dataset)))
    
    else:
        raise ValueError("Unknown dataset: {}".format(dataset_name))
    
    np.random.seed(42)
    
    if dataset_name == "SVHN":
        if hasattr(train_dataset, 'labels'):
            labels = np.array(train_dataset.labels)
        else:
            labels = np.array([label for label in train_dataset.labels])
    else:
        labels = np.array([label for _, label in train_dataset])
    
    class_indices = []
    for class_idx in range(num_classes):
        indices = np.where(labels == class_idx)[0]
        if len(indices) > 0:
            class_indices.append(indices)
    
    client_indices = [[] for _ in range(num_clients)]
    
    for class_idx, indices in enumerate(class_indices):
        if len(indices) == 0:
            continue
            
        np.random.shuffle(indices)
        
        proportions = np.random.dirichlet([alpha] * num_clients)
        split_sizes = (len(indices) * proportions).astype(int)
        split_sizes[-1] = len(indices) - np.sum(split_sizes[:-1])
        split_sizes = np.maximum(split_sizes, 0)
        
        splits = np.split(indices, np.cumsum(split_sizes)[:-1])
        
        for client_id in range(num_clients):
            if client_id < len(splits):
                client_indices[client_id].extend(splits[client_id])
    
    client_datasets = []
    for indices in client_indices:
        if len(indices) > 0:
            np.random.shuffle(indices)
            client_datasets.append(Subset(train_dataset, indices))
        else:
            client_datasets.append(Subset(train_dataset, [0]))
    
    if print_distribution:
        print_data_distribution(client_datasets, num_classes)
    
    return client_datasets, test_dataset