# -*- coding: utf-8 -*-
"""
FEDERATED LEARNING TRAINER - WITH WEIGHTED AVERAGE AGGREGATION
Weighted averaging based on client dataset sizes

KEY IMPROVEMENTS:
1. SGD with Momentum - Better FL convergence
2. Per-batch updates - 39× more updates per epoch
3. Weighted average aggregation - Clients with more data have more influence
4. Optimized gradient storage - Only stores what's needed for unlearning
5. Minimal model storage - Only saves final model
"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
from torch.utils.data import DataLoader

class SimpleTrainer:
    """
    Federated Learning Trainer - With Weighted Average Aggregation
    
    Clients are weighted by their dataset size during server aggregation.
    """
    
    def __init__(self, config, training_clipping_profile=None):
        """
        Initialize trainer with configuration and clipping profile
        """
        self.config = config
        self.training_clipping_profile = training_clipping_profile
        self.use_per_round_clipping = config.get('USE_PER_ROUND_CLIPPING', False)
        self.unlearn_id = config.get('UNLEARN_ID', 9)
        self.num_clients = config.get('NUM_CLIENTS', 10)
        
        # Detect GPU availability
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  Trainer using device: {self.device}")
        print(f"  Aggregation: WEIGHTED AVERAGE (by client dataset size)")
        print(f"  Optimized storage: Only storing gradients needed for unlearning")
        print(f"    - Unlearned client (ID={self.unlearn_id})")
        print(f"    - Average of gradients from all other clients")

    def get_clipping_value_for_round(self, round_num):
        """
        Get the clipping value C for a specific round during training
        """
        if self.use_per_round_clipping and self.training_clipping_profile is not None:
            return self.training_clipping_profile.get_clipping_value(round_num)
        else:
            return self.config['MAX_GRAD_NORM']

    def compute_gradient_norm_from_dict(self, grad_dict, norm_type="L2"):
        """
        Compute the norm of a gradient/update dictionary
        """
        if not grad_dict:
            return 0.0
        
        if norm_type == "L2":
            flat_list = []
            for key in grad_dict:
                if grad_dict[key] is not None:
                    flat_list.append(grad_dict[key].flatten())
            if flat_list:
                flat = torch.cat(flat_list)
                return torch.norm(flat, p=2).item()
            return 0.0
        else:
            max_val = 0.0
            for key in grad_dict:
                if grad_dict[key] is not None:
                    val = torch.max(torch.abs(grad_dict[key])).item()
                    max_val = max(max_val, val)
            return max_val

    def clip_gradients_dict(self, gradients, max_norm, norm_type="Linf"):
        """
        Clip the norm of a gradient dictionary
        """
        if max_norm <= 0 or not gradients:
            return gradients, 0.0, 1.0, False
        
        if norm_type == "L2":
            flat_grad = []
            for key in gradients:
                if gradients[key] is not None:
                    flat_grad.append(gradients[key].flatten())
            
            if not flat_grad:
                return gradients, 0.0, 1.0, False
                
            flat_grad = torch.cat(flat_grad)
            total_norm = torch.norm(flat_grad, p=2).item()
            
            if total_norm > max_norm:
                clip_coef = max_norm / (total_norm + 1e-6)
                clipped_gradients = {}
                for key in gradients:
                    if gradients[key] is not None:
                        clipped_gradients[key] = gradients[key] * clip_coef
                return clipped_gradients, total_norm, clip_coef, True
            else:
                return gradients, total_norm, 1.0, False
                
        else:  # Linf
            max_abs_value = 0.0
            for key in gradients:
                if gradients[key] is not None:
                    param_max = torch.max(torch.abs(gradients[key])).item()
                    max_abs_value = max(max_abs_value, param_max)
            
            if max_abs_value > max_norm:
                clip_coef = max_norm / (max_abs_value + 1e-6)
                clipped_gradients = {}
                for key in gradients:
                    if gradients[key] is not None:
                        clipped_gradients[key] = gradients[key] * clip_coef
                return clipped_gradients, max_abs_value, clip_coef, True
            else:
                return gradients, max_abs_value, 1.0, False

    def train_client(self, model, global_model, dataloader, round_num, client_id=None):
        """
        Standard Mini-Batch SGD with Momentum
        """
        # Move to device
        model = model.to(self.device)
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Get training parameters
        local_epochs = self.config.get('LOCAL_EPOCHS', 1)
        learning_rate = self.config.get('LEARNING_RATE', 0.01)
        
        # SGD with Momentum parameters
        momentum = 0.9
        weight_decay = 5e-4
        
        # Get clipping value for this round
        max_norm = self.get_clipping_value_for_round(round_num)
        norm_type = self.config.get('CLIPPING_NORM_TYPE', 'Linf')
        clipping_enabled = (max_norm > 0) and self.config.get('CLIP_GRADIENTS', True)
        
        # Set model to training mode
        model.train()
        
        # Store initial model parameters (before local training)
        initial_params = {}
        for name, param in model.named_parameters():
            initial_params[name] = param.data.clone()
        
        # Variable to store gradients from last epoch (for unlearning)
        gradients_from_last_epoch = None
        store_gradients = (client_id is not None)  # Store for all clients during original training
        
        # Create optimizer with momentum
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )
        
        # ========== LOCAL TRAINING FOR MULTIPLE EPOCHS ==========
        for epoch in range(local_epochs):
            # ========== BATCH LOOP: Standard mini-batch updates ==========
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                preds = model(x)
                loss = criterion(preds, y)
                
                # Backward pass (computes gradients)
                loss.backward()
                
                # ========== CLIP GRADIENTS IF ENABLED ==========
                if clipping_enabled and max_norm > 0:
                    # Collect gradients from model parameters
                    current_gradients = {}
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            current_gradients[name] = param.grad.data.clone()
                    
                    # Clip using original method
                    clipped_gradients, _, _, _ = self.clip_gradients_dict(
                        current_gradients, max_norm, norm_type
                    )
                    
                    # Apply clipped gradients back to model
                    for name, param in model.named_parameters():
                        if name in clipped_gradients and clipped_gradients[name] is not None:
                            param.grad = clipped_gradients[name].to(param.device)
                
                # ========== UPDATE MODEL AFTER EVERY BATCH ==========
                optimizer.step()
            
            # ========== STORE GRADIENTS FOR UNLEARNING (from last epoch only) ==========
            if store_gradients and epoch == local_epochs - 1:
                gradients_from_last_epoch = {}
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        gradients_from_last_epoch[name] = param.grad.cpu().clone()
        
        # ========== COMPUTE TOTAL UPDATE FOR SERVER (final - initial) ==========
        total_update = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in initial_params:
                    total_update[name] = (param.data - initial_params[name]).cpu().clone()
        
        return total_update, gradients_from_last_epoch

    def get_client_weights(self, client_datasets, exclude_client_id=None):
        """
        Compute weights for each client based on dataset size
        
        Returns:
            dict: {client_id: weight} where weight = samples_i / total_samples
        """
        # Get number of samples per client
        client_sizes = []
        for cid, dataset in enumerate(client_datasets):
            if exclude_client_id is not None and cid == exclude_client_id:
                continue
            client_sizes.append(len(dataset))
        
        total_samples = sum(client_sizes)
        
        # Compute weights
        weights = {}
        weight_idx = 0
        for cid, dataset in enumerate(client_datasets):
            if exclude_client_id is not None and cid == exclude_client_id:
                continue
            weights[cid] = client_sizes[weight_idx] / total_samples if total_samples > 0 else 1.0 / len(client_sizes)
            weight_idx += 1
        
        return weights

    def train_one_round(self, global_model, client_datasets, round_num, exclude_client_id=None):
        """
        Execute one round of federated learning with WEIGHTED AVERAGE aggregation
        """
        # Ensure global model is on correct device
        global_model = global_model.to(self.device)
        
        # Storage for this round - OPTIMIZED
        gradient_unlearn = None      # Gradients of the unlearned client
        gradient_sum_others = None   # Sum of gradients from all other clients
        all_client_updates = []      # All client total updates for averaging
        all_client_ids = []          # Track client IDs for weighting
        num_other_clients = 0        # Counter for other clients
        
        # Get learning rate
        learning_rate = self.config.get('LEARNING_RATE', 0.01)
        
        # Get clipping value for printing
        current_clip = self.get_clipping_value_for_round(round_num)
        
        # Print round info every 10 rounds or first round
        if round_num == 1 or round_num % 10 == 0:
            print(f"    Round {round_num}: lr={learning_rate}, C={current_clip:.6f}")
        
        # Compute client weights based on dataset sizes
        client_weights = self.get_client_weights(client_datasets, exclude_client_id)
        
        # ========== CLIENT LOOP: Each client computes updates ==========
        for cid, dataset in enumerate(client_datasets):
            # Skip excluded client (for scratch model training)
            if exclude_client_id is not None and cid == exclude_client_id:
                continue
            
            # Create data loader for this client
            dataloader = DataLoader(dataset, batch_size=self.config['BATCH_SIZE'], shuffle=True)
            
            # Create local copy of global model
            local_model = copy.deepcopy(global_model)
            
            # Client computes: total_update (for server) and gradients (for unlearning)
            client_update, client_gradients = self.train_client(
                local_model, global_model, dataloader, round_num, client_id=cid
            )
            
            # Store for server aggregation (total updates)
            if client_update is not None:
                all_client_updates.append(client_update)
                all_client_ids.append(cid)
            
            # ===== OPTIMIZED GRADIENT STORAGE =====
            # Only store gradients during original training (not scratch)
            if exclude_client_id is None and client_gradients is not None:
                if cid == self.unlearn_id:
                    # Store the unlearned client's gradients
                    gradient_unlearn = {k: v.clone() for k, v in client_gradients.items()}
                else:
                    # Accumulate sum of gradients from other clients
                    if gradient_sum_others is None:
                        gradient_sum_others = {k: v.clone() for k, v in client_gradients.items()}
                    else:
                        for k in gradient_sum_others.keys():
                            if k in client_gradients:
                                gradient_sum_others[k] += client_gradients[k]
                    num_other_clients += 1
        
        # ========== COMPUTE AVERAGE OF OTHER CLIENTS' GRADIENTS ==========
        avg_grads_others = None
        if gradient_sum_others is not None and num_other_clients > 0:
            avg_grads_others = {}
            for k in gradient_sum_others.keys():
                avg_grads_others[k] = gradient_sum_others[k] / num_other_clients
        
        # ========== SERVER AGGREGATION: WEIGHTED AVERAGE ==========
        if not all_client_updates:
            return global_model, None, None, {}
        
        # Initialize average update with zeros
        avg_update = {}
        for key in all_client_updates[0].keys():
            avg_update[key] = torch.zeros_like(all_client_updates[0][key])
        
        # ===== WEIGHTED AVERAGE: Apply weights to each client's update =====
        total_weight = 0.0
        for client_update, cid in zip(all_client_updates, all_client_ids):
            weight = client_weights.get(cid, 1.0 / len(all_client_updates))
            total_weight += weight
            
            for key in client_update.keys():
                if key in avg_update:
                    # Weighted contribution
                    avg_update[key] += weight * client_update[key]
        
        # Normalize by total weight (should be 1.0, but safe)
        if total_weight > 0:
            for key in avg_update.keys():
                avg_update[key] /= total_weight
        
        # ========== UPDATE GLOBAL MODEL ==========
        with torch.no_grad():
            for name, param in global_model.named_parameters():
                if name in avg_update:
                    update = avg_update[name].to(param.device)
                    param.data += update
        
        # ===== RETURN OPTIMIZED GRADIENT DATA =====
        gradient_data = {
            'unlearn_grads': gradient_unlearn,
            'avg_others': avg_grads_others,
            'num_other_clients': num_other_clients,
            'num_clients_total': len(client_datasets) if exclude_client_id is None else len(client_datasets) - 1,
            'client_weights': client_weights  # Include weights for reference
        }
        
        return global_model, gradient_data, avg_update

    def train_model(self, initial_model, client_datasets, test_loader, exclude_client_id=None, num_rounds=None):
        """
        Train model with WEIGHTED AVERAGE aggregation and OPTIMIZED storage for unlearning
        """
        if num_rounds is None:
            num_rounds = self.config['TRAIN_ROUNDS']
        
        # Move initial model to device
        initial_model = initial_model.to(self.device)
        global_model = copy.deepcopy(initial_model)
        
        # Storage for unlearning - OPTIMIZED
        gradient_history = []         # Stores dict with 'unlearn_grads' and 'avg_others'
        global_gradient_history = []  # Global updates per round (for unlearning weights)
        clipping_values_used = []     # Clipping values used (for verification)
        
        # Only store the final model
        model_T = None
        
        # Print phase header
        if exclude_client_id is not None:
            local_epochs = self.config.get('LOCAL_EPOCHS', 1)
            print("\n--- SCRATCH MODEL TRAINING (without client {}, {} local epochs) ---".format(
                exclude_client_id, local_epochs))
        else:
            local_epochs = self.config.get('LOCAL_EPOCHS', 1)
            dataset_name = self.config.get('DATASET', 'MNIST')
            model_type = self.config.get('MODEL_TYPE', 'CNN')
            print("\n--- ORIGINAL MODEL TRAINING ({} dataset, {} model, {} local epochs) ---".format(
                dataset_name, model_type, local_epochs))
            print(f"--- Aggregation: WEIGHTED AVERAGE (by client dataset size) ---")
            print(f"--- Optimized storage: Only storing gradients needed for unlearning ---")
        
        # Main training loop
        for round_num in range(1, num_rounds + 1):
            # Record clipping value for this round
            clip_val = self.get_clipping_value_for_round(round_num)
            clipping_values_used.append({
                'round': round_num,
                'clipping_value': clip_val,
                'phase': 'training'
            })
            
            # Train one round - returns optimized gradient data
            global_model, gradient_data, global_update = self.train_one_round(
                global_model, client_datasets, round_num, exclude_client_id
            )
            
            # Store for unlearning (only during original training, not scratch)
            if exclude_client_id is None:
                gradient_history.append(gradient_data)  # Contains unlearn_grads and avg_others
                global_gradient_history.append(global_update)
            
            # Store ONLY the final model (round T)
            if round_num == num_rounds:
                model_T = copy.deepcopy(global_model).cpu()
                print(f"  ✓ Stored final model (round {round_num})")
            
            # Evaluate every 10 rounds
            if round_num % 10 == 0:
                acc = self.evaluate(global_model, test_loader)
                print("    Round {:3d}: Accuracy = {:.4f}".format(round_num, acc))
        
        # Ensure final model is stored
        if model_T is None:
            model_T = copy.deepcopy(global_model).cpu()
        
        final_acc = self.evaluate(model_T, test_loader)
        
        # Return results with minimal storage
        return {
            'model_T': model_T,
            'model_T_minus_1': None,
            'models_per_round': [],
            'gradient_history': gradient_history,        # Contains unlearn_grads + avg_others
            'global_gradient_history': global_gradient_history,
            'final_acc': final_acc,
            'excluded_client': exclude_client_id,
            'clipping_values_used': clipping_values_used
        }

    def evaluate(self, model, test_loader):
        """
        Evaluate model accuracy on test dataset
        """
        model = model.to(self.device)
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = model(x)
                preds = outputs.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        
        model = model.cpu()
        return float(correct) / float(total) if total > 0 else 0.0

    def calculate_distance(self, model1, model2, norm_type="Linf"):
        """
        Calculate distance between two models using specified norm
        """
        model1_cpu = model1.cpu()
        model2_cpu = model2.cpu()
        
        params1 = model1_cpu.state_dict()
        params2 = model2_cpu.state_dict()
        
        if norm_type == "L2":
            total = 0.0
            for key in params1:
                if key in params2:
                    p1 = params1[key].float()
                    p2 = params2[key].float()
                    diff = p1 - p2
                    total += torch.sum(diff ** 2).item()
            return np.sqrt(total)
        else:  # Linf
            max_diff = 0.0
            for key in params1:
                if key in params2:
                    p1 = params1[key].float()
                    p2 = params2[key].float()
                    diff = torch.abs(p1 - p2)
                    max_diff = max(max_diff, torch.max(diff).item())
            return max_diff


def calculate_gradient_norm(gradient_dict):
    """
    Calculate L2 norm of a gradient dictionary
    """
    if not gradient_dict:
        return 0.0
    total = 0.0
    for key in gradient_dict:
        grad = gradient_dict[key].float()
        total += torch.sum(grad ** 2).item()
    return np.sqrt(total)