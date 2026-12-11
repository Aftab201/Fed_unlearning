# client.py
"""Client-side training and unlearning operations"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
import time
from utils import clip_gradients_dict, model_to_vector


class FederatedClient:
    """Handles client-side federated learning operations"""
    
    def __init__(self, client_id, device, criterion, clipping_profile=None):
        self.client_id = client_id
        self.device = device
        self.criterion = criterion
        self.clipping_profile = clipping_profile
    
    def train_local_model(self, model, dataloader, round_num, learning_rate, 
                          local_epochs, clip_gradients=True, norm_type='L2'):
        """
        Train client model locally with per-round dynamic clipping
        
        Returns:
            tuple: (trained_model, gradients_from_last_epoch, clipping_info, training_time)
        """
        start_time = time.time()
        
        model.train()
        model = model.to(self.device)
        
        # Get clipping value for this round
        max_norm = (self.clipping_profile.get_clipping_value(round_num) 
                   if self.clipping_profile else 0)
        
        # Store initial model parameters
        initial_params = {}
        for name, param in model.named_parameters():
            initial_params[name] = param.data.clone()
        
        # Variable to store gradients from last epoch
        gradients_from_last_epoch = None
        clipping_info = {
            'was_clipped': False,
            'total_norm': 0.0,
            'clip_ratio': 1.0,
            'max_norm': max_norm
        }
        
        # Local training for multiple epochs
        for epoch in range(local_epochs):
            optimizer = optim.SGD(model.parameters(), lr=learning_rate)
            
            # Reset accumulated gradients for this epoch
            accumulated_gradients = {}
            for name, param in model.named_parameters():
                accumulated_gradients[name] = torch.zeros_like(param.data)
            
            epoch_batch_count = 0
            
            # Accumulate gradients over all batches
            for data, target in dataloader:
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = self.criterion(output, target)
                loss.backward()
                
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        accumulated_gradients[name] += param.grad.data.clone()
                
                epoch_batch_count += 1
            
            # Average the accumulated gradients
            for name in accumulated_gradients:
                if epoch_batch_count > 0:
                    accumulated_gradients[name] /= epoch_batch_count
            
            # Clip gradients if enabled
            if clip_gradients and max_norm > 0:
                clipped_gradients, total_norm, clip_ratio, was_clipped = clip_gradients_dict(
                    accumulated_gradients, max_norm, norm_type
                )
                
                clipping_info['was_clipped'] = was_clipped
                clipping_info['total_norm'] = total_norm
                clipping_info['clip_ratio'] = clip_ratio
            else:
                clipped_gradients = accumulated_gradients
            
            # Store gradients from last epoch for unlearning
            if epoch == local_epochs - 1:
                gradients_from_last_epoch = {}
                for name in clipped_gradients:
                    if clipped_gradients[name] is not None:
                        gradients_from_last_epoch[name] = clipped_gradients[name].cpu().clone()
            
            # Update model using clipped gradients
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in clipped_gradients and clipped_gradients[name] is not None:
                        grad = clipped_gradients[name].to(param.device)
                        param.data -= learning_rate * grad
        
        training_time = time.time() - start_time
        return model, gradients_from_last_epoch, clipping_info, training_time
    
    def compute_model_update(self, trained_model, global_model):
        """Compute model update for secure aggregation"""
        update_vector = (model_to_vector(trained_model) - 
                        model_to_vector(global_model))
        return update_vector.cpu().numpy()


class UnlearningClient:
    """Handles client-side operations for unlearning"""
    
    def __init__(self, client_id, dimension, threshold):
        self.client_id = client_id
        self.dimension = dimension
        self.threshold = threshold
    
    def generate_noise(self, sigma):
        """Generate DP noise from Gaussian distribution"""
        return np.random.normal(0, sigma, self.dimension).astype(np.float32)