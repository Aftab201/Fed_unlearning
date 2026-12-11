# utils.py
"""Utility functions for model manipulation and quantization"""

import torch
import numpy as np
from torch.utils.data import Subset
import random

# Try to import quantize functions from Flower
try:
    from flwr.common.secure_aggregation.quantization import quantize, dequantize
    print("Successfully imported quantization functions from Flower")
except ImportError:
    print("Flower not available, using custom quantization functions")
    
    def quantize(vectors, clipping_range, target_range):
        """Quantize floating-point vectors to integers."""
        quantized_vectors = []
        for vector in vectors:
            scaled_vector = np.clip(vector, -clipping_range, clipping_range)
            quantized = (scaled_vector / clipping_range) * (target_range // 2)
            quantized = quantized.astype(np.int64)
            quantized_vectors.append(quantized)
        return quantized_vectors

    def dequantize(quantized_vectors, clipping_range, target_range):
        """Dequantize integer vectors back to floating-point."""
        dequantized_vectors = []
        for vector in quantized_vectors:
            dequantized = (vector.astype(np.float64)) / (target_range // 2) * clipping_range
            dequantized_vectors.append(dequantized)
        return dequantized_vectors


def quantize_vector(vector, clipping_range, target_range):
    """Quantize a single vector using the library's method"""
    return quantize([vector], clipping_range, target_range)[0]


def dequantize_vector(vector, clipping_range, target_range):
    """Dequantize a single vector using the library's method"""
    return dequantize([np.array(vector)], clipping_range, target_range)[0]


def model_to_vector(model):
    """Convert model parameters to a flat vector"""
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def vector_to_model(vector, model):
    """Convert flat vector back to model parameters"""
    pointer = 0
    for param in model.parameters():
        num_param = param.numel()
        param.data = vector[pointer:pointer+num_param].view(param.size())
        pointer += num_param
    return model


def state_dict_to_vector(state_dict):
    """Convert state_dict to flat vector"""
    return torch.cat([v.view(-1) for v in state_dict.values()])


def vector_to_state_dict(vector, state_dict_template):
    """Convert flat vector back to state_dict"""
    new_state_dict = {}
    pointer = 0
    for name, param in state_dict_template.items():
        num_param = param.numel()
        new_state_dict[name] = vector[pointer:pointer+num_param].view(param.size())
        pointer += num_param
    return new_state_dict


def split_iid(dataset, num_clients, seed=42):
    """Split dataset into IID subsets for clients"""
    random.seed(seed)
    num_samples = len(dataset) // num_clients
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    subsets = []
    for i in range(num_clients):
        start = i * num_samples
        end = start + num_samples
        subset = Subset(dataset, indices[start:end])
        subsets.append(subset)
    return subsets


def clip_gradients_dict(gradients_dict, max_norm, norm_type='L2'):
    """
    Clip gradients stored in a dictionary
    
    Args:
        gradients_dict: Dictionary of gradient tensors
        max_norm: Maximum allowed norm
        norm_type: 'L2' or 'Linf' for different clipping types
    
    Returns:
        clipped_gradients: Dictionary of clipped gradients
        total_norm: Total norm before clipping
        clip_ratio: Ratio of clipping applied
        was_clipped: Boolean indicating if clipping occurred
    """
    if max_norm <= 0:
        return gradients_dict, 0.0, 0.0, False
    
    # Flatten all gradients into a single vector for norm calculation
    flattened_grads = []
    for grad in gradients_dict.values():
        if grad is not None:
            flattened_grads.append(grad.view(-1))
    
    if not flattened_grads:
        return gradients_dict, 0.0, 0.0, False
    
    all_grads = torch.cat(flattened_grads)
    
    # Calculate total norm
    if norm_type == 'L2':
        total_norm = torch.norm(all_grads).item()
    elif norm_type == 'Linf':
        total_norm = torch.max(torch.abs(all_grads)).item()
    else:
        raise ValueError(f"Unsupported norm type: {norm_type}")
    
    # Apply clipping if needed
    was_clipped = total_norm > max_norm
    
    if was_clipped:
        if norm_type == 'L2':
            clip_coef = max_norm / (total_norm + 1e-12)
            clipped_gradients = {}
            for name, grad in gradients_dict.items():
                if grad is not None:
                    clipped_gradients[name] = grad * clip_coef
                else:
                    clipped_gradients[name] = None
            clip_ratio = total_norm / max_norm
        elif norm_type == 'Linf':
            clip_ratio = total_norm / max_norm
            clipped_gradients = {}
            for name, grad in gradients_dict.items():
                if grad is not None:
                    clipped_gradients[name] = torch.clamp(grad, -max_norm, max_norm)
                else:
                    clipped_gradients[name] = None
    else:
        clipped_gradients = gradients_dict.copy()
        clip_ratio = 1.0
    
    return clipped_gradients, total_norm, clip_ratio, was_clipped